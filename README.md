# alphabench

A small Python package for running configurable benchmarks with a reusable
AlphaGenome model. CAGI5 and eQTL are built-in benchmarks. Other benchmarks can
live in this package or in independently installed Python packages.

Version 0.2.0 adds the AlphaGenome-eQTL benchmark with bundled variant tables and
tissue mappings. Existing YAML configs remain valid. The download stage caches
GENCODE gene and splice-site annotations for the shared model loader.

The lifecycle is explicit:

```text
download → process → check readiness → load model → predict → metrics → report
```

Sequential execution loads one model instance. Parallel execution starts one
persistent process per selected GPU, loads one model replica in each process,
and distributes complete benchmarks through a shared queue. Workers reuse their
model for subsequent benchmarks. Each GPU must fit a complete model and its
inference workload.

## Installation

Use Python 3.11+ in your remote server's AlphaGenome environment:

```bash
cd alphabench
python -m pip install -e .
```

The package deliberately does not install or change JAX/AlphaGenome: use the
versions appropriate for your server. If AlphaGenome Research is not installed,
follow its [installation instructions](https://github.com/google-deepmind/alphagenome_research)
and the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
The upstream research package can be installed with:

```bash
python -m pip install 'git+https://github.com/google-deepmind/alphagenome_research.git'
```

For Hugging Face weights, accept the model terms and authenticate before starting
GPU workers, for example with `hf auth login` or an existing `HF_TOKEN`. Workers
use the same checkpoint cache; GPU model replicas occupy separate device memory.

This implementation has not been run against AlphaGenome or remote GPUs. Local
checks cover syntax, formatting, loader configuration, and eQTL parity against
the original scripts using controlled model outputs and supplied prediction files.

## Commands

From the package directory:

```bash
alphabench list
alphabench status --config configs/cagi5.yaml
alphabench download --config configs/cagi5.yaml
alphabench process --config configs/cagi5.yaml
CUDA_VISIBLE_DEVICES=0 alphabench run --config configs/cagi5.yaml
```

Or perform all stages with one command:

```bash
CUDA_VISIBLE_DEVICES=0 alphabench all --config configs/cagi5.yaml
```

`run` requires prepared data and never downloads or processes it implicitly.
`process` requires downloaded data. All stages reuse valid existing artifacts.
`status` returns exit code 1 when a selected benchmark is not ready; failed runs
also return exit code 1.

Select named benchmark instances with repeatable arguments:

```bash
alphabench run --config configs/cagi5.yaml \
  --benchmark cagi5_enformer_mapping \
  --benchmark cagi5_borzoi_mapping
```

Disabled entries are skipped by default; explicitly naming one runs it anyway.
Relative data, output, and supplied FASTA paths resolve against the YAML file's
directory, independently of the shell's working directory. Unknown configuration
fields and duplicate YAML keys are errors.

## eQTL benchmark

The built-in `eqtl` benchmark reproduces the prediction-table construction and
metric calculations in [calengil/AlphaGenome-eQTL](https://github.com/calengil/AlphaGenome-eQTL),
pinned to commit `79c4cdf144a2ea21ec249b6e0d61902ce73e6ebb`. All three variant tables
and the tissue mapping are included in the installed package, with SHA-256 checksums.
They are not downloaded at runtime. `download` still obtains the shared reference
and model annotations, reusing the cache when available.

```bash
python -m pip install -e .
alphabench download --config configs/eqtl.yaml
alphabench process --config configs/eqtl.yaml
CUDA_VISIBLE_DEVICES=0 alphabench run --config configs/eqtl.yaml
```

The config runs SNVs, merged indels, and split indels with `fold_1`. Select one
with `--benchmark eqtl_snv`, `--benchmark eqtl_indel_merged`, or
`--benchmark eqtl_indel_split`. With one visible GPU, the same loaded model is
reused for all three. To run alongside CAGI5, copy these benchmark entries into
your existing suite config; no model-loader changes are needed.

The original procedure is preserved:

- Inner join the input table with the tissue mapping on `dataset_id`.
- Use the recommended RNA-seq `GeneMaskLFCScorer`, variant-centred 1,048,576-bp
  intervals, and explicit `+` interval strand. Positions and indel alleles are
  passed through without conversion or normalization.
- Call `tidy_scores` with `match_gene_strand=True` and
  `include_extended_metadata=True`; remove gene-ID version suffixes and average
  raw scores by gene and `gtex_tissue`.
- Preserve duplicate mapping/target rows and the complete gene-by-mapped-tissue
  output. Missing gene/tissue predictions become `0.0`; existing NaNs remain NaNs.
- Append `_b38` to exported variant IDs, sort stably by tissue, cast predictions
  and coefficient targets to float32, and define a positive sign as `beta >= 0`
  before casting beta. Retain both AUROC- and AUPRC-labelled copies in the sign file.
- Compute AUROC for sign and Spearman for coefficient within each tissue after
  dropping missing target/prediction pairs. Skip undefined tissue metrics and
  weight eligible tissue metrics by their evaluated row counts. AUPRC is not
  computed by the original metric script. Undefined aggregate metrics are stored
  as JSON `null` and printed as `nan`.

Each result directory contains `predictions.parquet`, `metrics.json`, the normal
run manifest, resumable `batches/*.parquet`, and `<dataset>_coeff.feather` and
`<dataset>_sign.feather`. The Feather column order, dtypes, row order, and duplicate
rows match the original script given identical model scores. Those Feather files
can be passed directly to the upstream `code/eqtl_metrics.py`.

The upstream script uses the hosted AlphaGenome API; alphabench uses its shared
local research model. Matching checkpoint names alone does not establish bitwise
equality across these backends. Exact GPU prediction parity has not been verified;
it also depends on weights, reference/annotation versions, library versions and
numerical execution. The scorer lookup intentionally matches upstream's
`RECOMMENDED_VARIANT_SCORERS["RNA_SEQ"]` rather than substituting a custom scorer.
The historical scorer string in exported files is retained verbatim.

CPU parity tests execute the unmodified upstream scripts against controlled
scores, compare both Feather tables exactly, and verify checkpoint reuse:

```bash
python -m unittest discover -s tests -v
```

See [eQTL provenance](src/alphabench/assets/eqtl/README.md) for the bundled inputs
and reference scripts.

## Multiple GPUs

Enable both example benchmark instances in `configs/cagi5.yaml`, then run:

```bash
CUDA_VISIBLE_DEVICES=2,5 alphabench all --config configs/cagi5.yaml
```

The example uses `execution.mode: auto`, so the two benchmarks can run on
different GPUs. One configured benchmark still uses one GPU: this runner does
not split a benchmark's variants across devices.

```yaml
execution:
  mode: auto       # sequential, parallel, or auto
  devices: auto    # or [0, 1], within the visible GPU set
```

- `sequential`: one worker on the first selected GPU, benchmarks in config order.
- `parallel`: one worker per selected GPU, capped by the number of benchmarks.
- `auto`: the same worker allocation, naturally sequential with one selected GPU.

You can override execution settings on the command line:

```bash
CUDA_VISIBLE_DEVICES=2,5 alphabench run --config configs/cagi5.yaml \
  --execution parallel --devices 0,1
```

Here, index `0` refers to mask entry `2`, and index `1` to mask entry `5`.
GPU UUID and MIG mask tokens are forwarded unchanged. With no visibility mask,
devices are discovered in `nvidia-smi` order. GPU discovery does not import JAX
in the parent process. Each spawned worker sees only its assigned GPU, sets the
mask before importing JAX, and uses its local GPU `0`.

The CAGI5 `max_workers` setting controls AlphaGenome's scoring threads within a
GPU worker; it is separate from GPU worker allocation. Python output is collected
by the parent and labeled with the benchmark ID and GPU index. Native library
output can still go directly to the terminal. Benchmark failures are recorded
individually; surviving workers continue with remaining benchmarks.

## CAGI5 procedure

The built-in benchmark ports the supplied script. The complete input table is
downloaded from [Zenodo](https://zenodo.org/records/17453603), with its published
MD5 checksum. The reference is the exact
[UCSC hg38 FASTA](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz)
requested for this project. Processing decompresses it and creates its `.fai`
index before model construction. The example config also supplies UCSC's MD5
checksum for this compressed FASTA.

The model also uses the upstream GENCODE v46 gene annotation and splice-site
start/end tables for hg38 (about 343 MB combined). `download` caches these Feather
files once alongside the reference; they are already processed and need no
decompression. `status` and `run` check them before GPU workers start. AlphaGenome's
variant path currently enters splice-junction code even for the DNASE scorer, so
omitting these inputs can raise `None is not a valid value for jnp.array`.
The loader supplies gene annotations as well, so AlphaGenome can construct its
reference gene masks correctly.

Default annotation URLs match AlphaGenome's upstream organism settings: GENCODE
v46 for hg38 and vM23 for mm10. To override them, supply all three URLs under
`model.annotations.<organism>` using keys `gtf`, `splice_site_starts`, and
`splice_site_ends`. These annotations must match the selected genome assembly.

When updating from 0.1.0, keep your current config and prepared data, run
`alphabench download --config configs/cagi5.yaml`, and start a new run. Reprocessing
the variant table is unnecessary for this update. Existing runs cannot be resumed
across this change in model inputs.

Defaults preserve these choices from the script:

- Strict `Tags > 10` filtering.
- Zero-based source positions converted with `Position + 1`.
- The supplied Enformer ontology mapping, or the supplied Borzoi mapping.
- A 1,048,576 bp interval and DNASE center-mask scorer with width 501 and DIFF_SUM.
- An arithmetic mean across all matching track scores (`tracks_mean`).

`enformer` and `borzoi` name ontology mapping profiles; both configurations run
the AlphaGenome checkpoint selected under `model`.

The source table includes loci outside these mappings. By default they are
explicitly excluded and recorded in the preparation manifest. Set
`unmapped_loci: error` to reject them, or provide a custom `locus_to_ontology`
mapping. Optional `loci: [F9, HBB]` restricts the benchmark to particular loci.
The package preserves the original `Element`, adds a normalized `locus`, and
retains stable source `row_id` values.

The coordinate convention is inherited from the supplied script, not inferred
from the file name. Processing checks REF alleles against hg38 by default and
fails with examples on a mismatch. `position_base: 1` is available for a verified
one-based input. Indels retain the source representation with `-` converted to
an empty allele; no additional left-normalization is performed.

For each dataset row, every requested variant/ontology pair must have a finite
score. Per-variant track counts are checked against the loaded model metadata,
without assuming a fixed number of tracks. Multiple tracks per ontology are
averaged and retain their track counts.
`tracks_mean` weights these ontology means by their track counts, reproducing
the original script's mean. Use `score_aggregation: ontologies_mean` for equal
weight per ontology instead. Duplicate variants across assays are scored once.

Metrics use `Value` as the target and report signed Pearson and Spearman
correlations overall and per original `(Element, Cell_Type)` assay. The macro
mean is the arithmetic mean of defined per-assay correlations, with the number
of included groups recorded for each metric. Nonfinite target/prediction pairs
are counted and excluded from correlations. Constant groups and groups with
fewer than three finite pairs have null correlations and an explicit reason.
No absolute values, fitted transforms, or target-dependent sign selection are
applied. These are explicit project defaults, not a claim to reproduce every
published CAGI5 evaluation protocol.

Download checks use recorded URL, checksum setting, file size, and modification
time; hashes are computed during download, not on every status call. Processing
manifests invalidate artifacts when inputs, reference files, or config change.
Downloads and Parquet/JSON outputs are committed using temporary files.
Interrupted downloads restart on the next download command.

To reuse an existing uncompressed reference:

```yaml
references:
  hg38:
    fasta_path: /path/to/hg38.fa
```

`process` creates or rebuilds the adjacent `.fai` when necessary, so that location
must be writable if its index is absent or stale. A custom `variants_url` should
also specify its checksum, or set `variants_checksum: null` to disable the
default Kircher MD5 expectation.

## Results and resuming

Each execution creates a new directory:

```text
results/<UTC-timestamp>-<random-id>/
├── run.json
├── summary.json
└── <benchmark-id>/
    ├── manifest.json
    ├── predictions.parquet
    ├── predictions.tsv
    ├── raw_scores.parquet
    ├── metrics.json
    ├── batches/*.parquet
    └── error.log             # only on failure
```

Manifests record resolved settings, input file identities, filtering counts,
model selection, package versions, status, and elapsed time. Config source URLs
and file paths are retained for reproducibility.

Completed inference batches survive interruption:

```bash
CUDA_VISIBLE_DEVICES=0 alphabench run --config configs/cagi5.yaml \
  --resume results/<existing-run-directory>
```

Resume requires matching model, benchmark configuration, and prepared data.
GPU choices may change. Completed predictions are reused; otherwise completed
score batches are reused. A model still loads in each participating worker.

Recompute metrics from a benchmark's saved predictions without loading a model
or accessing the original input/reference files:

```bash
alphabench metrics --result-dir results/<run>/<benchmark-id>
```

## Adding a benchmark

Subclass `Benchmark`, declare a Pydantic settings class, and implement:

```python
from pathlib import Path

from alphabench.benchmark import Benchmark
from alphabench.config import Settings
from alphabench.resources import Download


class MyConfig(Settings):
    data_url: str


class MyBenchmark(Benchmark):
    config_class = MyConfig

    @property
    def downloads(self):
        return [Download(self.data_dir / "my_benchmark" / "input.tsv", self.config.data_url)]

    @property
    def prepared_path(self) -> Path:
        return self.data_dir / "my_benchmark" / "prepared.parquet"

    def prepare_dataset(self):
        # Return (a pandas DataFrame, a dict of filtering/preparation counts).
        ...

    def predict(self, model, dataset, *, output_dir: Path, resume: bool):
        # Return a pandas DataFrame with row IDs, targets, and predictions.
        ...

    def compute_metrics(self, predictions) -> dict:
        # Return JSON-serializable metrics, using None for undefined values.
        ...
```

The ellipses mark the three dataset-specific implementations. Keep prepared
paths distinct for configurations producing different datasets; the CAGI5
implementation uses a config fingerprint. Increment the class's `data_version`
when changing preparation semantics. Import GPU libraries only inside inference
methods so CPU lifecycle commands and parent processes remain GPU-independent.

If reference data is required, override `reference_names` with the relevant
configured reference names. Override `validate_model_config` for declarative
constraints and `validate_model` for loaded-model capabilities. The base class
handles downloading, readiness checks, processing manifests, result saving,
reporting, and run orchestration. Override `report` or `save_results` for custom
artifacts. Keep constructors free of downloads, model initialization, and other
side effects; metrics must work using only config and saved predictions.

An installed external package needs no changes to alphabench:

```yaml
benchmarks:
  my_instance:
    type: my_package.benchmarks:MyBenchmark
    config:
      data_url: https://example.org/data.tsv
```

For a built-in short name, add a single entry to `registry.BUILTINS`.

For direct Python use, build benchmarks and load the model explicitly:

```python
from pathlib import Path

from alphabench.config import load_config
from alphabench.models import annotation_downloads, load_model
from alphabench.registry import build_benchmark
from alphabench.resources import make_references

suite = load_config(Path("configs/cagi5.yaml"))
benchmark = build_benchmark(suite.benchmarks["cagi5_enformer_mapping"], suite)
benchmark.download()
benchmark.process()
benchmark.validate_model_config(suite.model)
references = make_references(suite)
for resources in annotation_downloads(suite.model, references).values():
    for resource in resources.values():
        resource.download()
model = load_model(suite.model, references)
benchmark.run(model, output_dir=Path("my-run"), model_config=suite.model)
```

Set `CUDA_VISIBLE_DEVICES` in the shell before launching this Python script.
Subsequent benchmarks can reuse the same model object as long as their model
and reference requirements agree.
