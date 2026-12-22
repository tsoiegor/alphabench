# alphabench

A Python package for configurable AlphaGenome benchmarks. Version 0.3.0
supports AG1 locally, AG1 through the hosted API, and AG2 through the hosted
API. CAGI5 and eQTL are built-in benchmarks. The model backend and checkpoint
are selected in YAML, and benchmarks retain their dataset preparation, score
aggregation, metrics and output formats.

| Backend | Configuration value | Inference environment |
| --- | --- | --- |
| AlphaGenome 1 local | `alphagenome_local` | AlphaGenome Research and CUDA-enabled JAX |
| AlphaGenome 1 API | `alphagenome_api` | AlphaGenome SDK 2.0.0, version 1 client |
| AlphaGenome 2 API | `alphagenome2_api` | AlphaGenome SDK 2.0.0, version 2 client |

Each run uses one configured backend and checkpoint for all selected benchmarks.
Local execution uses persistent GPU workers. Hosted execution uses one persistent
API worker with configurable concurrent scoring requests.

The benchmark lifecycle is:

```text
download → process → check readiness → load model → predict → metrics → report
```

## Installation and quick start

Python 3.11 or newer is required. The local research models and hosted clients
use different SDK versions, so use separate Python environments.

### AlphaGenome 1 local

Use an existing CUDA-enabled AlphaGenome Research environment or create one
following the [AlphaGenome Research installation guide](https://github.com/google-deepmind/alphagenome_research)
and the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
The local backend was tested with `alphagenome==0.7.0`,
`alphagenome_research==0.3.0` and `jax==0.10.2`.

In that environment, install alphabench:

```bash
cd alphabench
python -m pip install -e .
```

For Hugging Face weights, accept the AlphaGenome model terms and authenticate
with `hf auth login` or an existing `HF_TOKEN`. Kaggle is also supported through
`model.source: kaggle`, with Kaggle authentication configured separately.

Select the local model in the YAML:

```yaml
model:
  backend: alphagenome_local
  source: huggingface
  checkpoint: fold_1
  references:
    homo_sapiens: hg38
```

Check GPU availability and run CAGI5 on the selected GPU:

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 alphabench all --config configs/cagi5_ag1.yaml
```

Run eQTL with the same backend:

```bash
CUDA_VISIBLE_DEVICES=0 alphabench all --config configs/eqtl_ag1.yaml
```

The `all` command downloads the necessary resources, prepares the benchmark
data and runs inference. See the [Commands](#commands) section for individual
stages and resuming.

### Hosted API environment (AG1 and AG2)

Create and activate a separate environment for both hosted clients:

```bash
cd alphabench
python3.11 -m venv .venv-api
source .venv-api/bin/activate
python -m pip install -e '.[api]'
```

The `api` extra installs `alphagenome==2.0.0`. Both versions of the hosted client
are available in this environment. A local GPU, JAX, AlphaGenome Research and
local checkpoint weights are unnecessary for hosted inference.

Provide an AlphaGenome API key through the `ALPHA_GENOME_API_KEY` environment
variable. See the [AlphaGenome API documentation](https://google-deepmind-alphagenome.readthedocs-hosted.com/)
for API access. In Bash:

```bash
read -rsp 'AlphaGenome API key: ' ALPHA_GENOME_API_KEY
printf '\n'
export ALPHA_GENOME_API_KEY
```

The key is read from the environment at runtime. Run manifests contain the
model configuration and checkpoint.

### AlphaGenome 1 API

Use the same AG1 configurations as for local inference. Set the backend to
`alphagenome_api` in the chosen file and use the API environment:

```yaml
model:
  backend: alphagenome_api
  checkpoint: fold_1
  references:
    homo_sapiens: hg38
execution:
  mode: sequential
  devices: auto
```

For hosted CAGI5, set `max_workers: 5` in each CAGI5 benchmark configuration
to control concurrent API requests. With the API environment activated and
the key exported, run the desired AG1 experiment:

```bash
alphabench all --config configs/cagi5_ag1.yaml
alphabench all --config configs/eqtl_ag1.yaml
alphabench all --config configs/all_ag1.yaml
```

### AlphaGenome 2 API

The AG2 configurations already select the version 2 API:

```yaml
model:
  backend: alphagenome2_api
  checkpoint: fold_1
  references:
    homo_sapiens: hg38
  api_requests_per_second: 3.4
execution:
  mode: sequential
```

Run the desired AG2 experiment:

```bash
alphabench all --config configs/cagi5_ag2.yaml
alphabench all --config configs/eqtl_ag2.yaml
alphabench all --config configs/all_ag2.yaml
```

The CAGI5 entries use the five selected alternative AG2 conditions. See
[AG2 conditions](#ag2-conditions) for their ontology mappings.

### Configuration files

The repository provides six standalone YAML configurations:

| Configuration | Backend | Benchmarks |
| --- | --- | --- |
| `configs/cagi5_ag1.yaml` | AG1 local or API | CAGI5, three ontology mappings |
| `configs/cagi5_ag2.yaml` | AG2 API | CAGI5, three ontology mappings with selected alternative conditions |
| `configs/eqtl_ag1.yaml` | AG1 local or API | eQTL, SNVs and merged/split indels |
| `configs/eqtl_ag2.yaml` | AG2 API | eQTL, SNVs and merged/split indels |
| `configs/all_ag1.yaml` | AG1 local or API | CAGI5 and eQTL |
| `configs/all_ag2.yaml` | AG2 API | CAGI5 and eQTL |

Each configuration contains one `model` and all its benchmark settings. The
AG1 files default to local inference. Set `model.backend: alphagenome_api` to
use the hosted AG1 client in the same configuration.

All six configurations default to `fold_1`. For AG1, available checkpoint
names are `all_folds` and `fold_0` through `fold_3`. AG2 supports `all_folds` and
`fold_1`. Set `model.checkpoint` to switch checkpoints. API checkpoint names are
resolved explicitly and are case-insensitive. Historical AG2 configs with
lowercase `fold_1` requested the API default in the old runner. Use `all_folds`
in the unified runner to reproduce those ALL_FOLDS experiments.

The combined configurations contain the three CAGI5 and three eQTL benchmark
instances in a single suite. For example, to run both benchmarks:

```bash
# AG1 local (select an available GPU)
CUDA_VISIBLE_DEVICES=0 alphabench all --config configs/all_ag1.yaml

# AG2 API (in the hosted API environment)
alphabench all --config configs/all_ag2.yaml
```

## Commands

From the repository directory, in the environment for the selected backend:

```bash
alphabench list
alphabench status --config configs/cagi5_ag1.yaml
alphabench download --config configs/cagi5_ag1.yaml
alphabench process --config configs/cagi5_ag1.yaml
CUDA_VISIBLE_DEVICES=0 alphabench run --config configs/cagi5_ag1.yaml
```

For a hosted model, substitute its config and use the API environment, for
example:

```bash
alphabench download --config configs/cagi5_ag2.yaml
alphabench process --config configs/cagi5_ag2.yaml
alphabench status --config configs/cagi5_ag2.yaml
alphabench run --config configs/cagi5_ag2.yaml
```

`run` requires prepared data. `process` requires downloaded data. The `all`
command performs every stage. All stages reuse valid existing artifacts.
`status` returns exit code 1 when a selected benchmark is not ready, and failed
runs also return exit code 1. Hosted `download`, `process` and `status` work
without API credentials. The key is required when hosted inference begins.

Select named benchmark instances using repeatable `--benchmark` arguments:

```bash
alphabench run --config configs/cagi5_ag2.yaml \
  --benchmark cagi5_enformer_mapping \
  --benchmark cagi5_borzoi_tubule_mapping
```

Disabled entries are skipped by default. Explicitly naming one runs it anyway.
Relative data, output, and supplied FASTA paths resolve against the YAML file's
directory, independently of the shell's working directory. Unknown configuration
fields and duplicate YAML keys are errors.

## eQTL benchmark

The built-in `eqtl` benchmark reproduces the prediction-table construction and
metric calculations in [calengil/AlphaGenome-eQTL](https://github.com/calengil/AlphaGenome-eQTL),
pinned to commit `79c4cdf144a2ea21ec249b6e0d61902ce73e6ebb`. All three variant
tables and tissue mappings are bundled with SHA-256 checksums. The `download`
stage obtains the shared reference genome and, for local inference, model
annotations.

Use the config for your backend. For AG1 API, select the hosted backend in
`configs/eqtl_ag1.yaml` first.

```bash
# AG1 local
CUDA_VISIBLE_DEVICES=0 alphabench all --config configs/eqtl_ag1.yaml

# AG1 API
alphabench all --config configs/eqtl_ag1.yaml

# AG2 API
alphabench all --config configs/eqtl_ag2.yaml
```

Each config runs SNVs, merged indels and split indels with `fold_1` by default.
Select `--benchmark eqtl_snv`, `--benchmark eqtl_indel_merged` or
`--benchmark eqtl_indel_split` to run a single dataset.

The original procedure is preserved:

- Inner join the input table with the tissue mapping on `dataset_id`.
- Use the recommended RNA-seq `GeneMaskLFCScorer`, variant-centred 1,048,576-bp
  intervals, and explicit `+` interval strand. Positions and indel alleles are
  passed through in their source representation.
- Use `tidy_scores` with `match_gene_strand=True` and extended track metadata.
  Remove gene-ID version suffixes and average raw scores by gene and tissue.
- Preserve duplicate mapping/target rows and the complete gene-by-mapped-tissue
  output. Missing gene/tissue predictions become `0.0`. Existing NaNs remain NaNs.
- Append `_b38` to exported variant IDs, sort stably by tissue, cast predictions
  and coefficient targets to float32, and define a positive sign as `beta >= 0`
  before casting beta. Retain both AUROC- and AUPRC-labelled copies in the sign file.
- Compute AUROC for sign and Spearman for coefficient within each tissue after
  dropping missing target/prediction pairs. Skip undefined tissue metrics and
  weight eligible tissue metrics by their evaluated row counts. The historical
  script computes AUROC and Spearman. Undefined aggregate metrics are stored as
  JSON `null` and printed as `nan`.

AG1 local and AG1 API select GTEx tracks using `gtex_tissue` metadata. AG2
uses the bundled [AG2 tissue mapping](src/alphabench/assets/eqtl/ag2_tissue_mapping.tsv),
derived from exact ontology identifier matches for all 49 GTEx tissues.
The v2 adapter requests each condition and retains observed RNA-seq tracks
from the GTEx data source. This preserves the complete gene-by-tissue export
and the original tissue labels across backends.

For AG2, the complete SNV dataset contains 6,208 unique variants and therefore
requires 304,192 variant/condition scores. Each indel dataset contains 829
unique variants and requires 40,621 variant/condition scores. Use the
`--benchmark` selection when running these experiments individually.

Each result directory contains `predictions.parquet`, `metrics.json`, the run
manifest, resumable `batches/*.parquet`, and `<dataset>_coeff.feather` and
`<dataset>_sign.feather`. The Feather column order, dtypes, row order and duplicate
rows follow the original script. Those files can be passed directly to the
upstream `code/eqtl_metrics.py`.

See [eQTL provenance](src/alphabench/assets/eqtl/README.md) for the bundled inputs
and reference scripts.

## Execution and parallelism

### Local models and multiple GPUs

For the local AG1 backend, use `CUDA_VISIBLE_DEVICES` to select available GPUs:

```bash
CUDA_VISIBLE_DEVICES=2,5 alphabench all --config configs/cagi5_ag1.yaml
```

With `execution.mode: auto`, benchmark instances are distributed across the
selected GPUs. Each GPU owns a complete model replica and scores whole
benchmark instances.

```yaml
execution:
  mode: auto       # sequential, parallel, or auto
  devices: auto    # or [0, 1], within the visible GPU set
```

- `sequential` uses one worker on the first selected GPU and executes
  benchmarks in config order.
- `parallel` uses one persistent worker per selected GPU, capped by the number
  of benchmarks.
- `auto` uses the same worker allocation and runs sequentially with one GPU.

You can override execution settings on the command line:

```bash
CUDA_VISIBLE_DEVICES=2,5 alphabench run --config configs/cagi5_ag1.yaml \
  --execution parallel --devices 0,1
```

Here, index `0` refers to mask entry `2`, and index `1` to mask entry `5`.
GPU UUID and MIG mask tokens are forwarded unchanged. With no visibility mask,
devices are discovered in `nvidia-smi` order. Each spawned worker sets its mask
before importing JAX and uses its local GPU `0`.

### Hosted API models

AG1 API and AG2 API execute benchmarks in a single persistent API worker.
Set `execution.mode: sequential` and leave `execution.devices: auto`.
The worker initializes one client and reuses it across selected benchmarks.
GPU allocation is specific to the local backend.

CAGI5 and eQTL both expose `batch_size` for inference checkpoints and
`max_workers` for concurrent scoring calls. API options under `model` include
`api_timeout` (channel initialization timeout, in seconds, default 30) and
`api_requests_per_second` (optional request pacing). The supplied AG2 configs
use 3.4 requests per second. Temporary quota and service errors are retried
with bounded delays.

Logs are labeled with the benchmark ID and the worker type/index. Benchmark
failures are recorded individually, allowing surviving workers to continue.

## CAGI5 procedure

The built-in benchmark ports the supplied script. The complete input table is
downloaded from [Zenodo](https://zenodo.org/records/17453603), with its published
MD5 checksum. The reference is the exact
[UCSC hg38 FASTA](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz)
requested for this project. Processing decompresses it and creates its `.fai`
index before model construction. The example config also supplies UCSC's MD5
checksum for this compressed FASTA.

Local AG1 inference also uses the upstream GENCODE v46 gene annotation and
splice-site start/end tables for hg38 (about 343 MB combined). `download` caches
these Feather files alongside the reference, and `status` and `run` validate them
before local model construction. AlphaGenome's variant path needs splice
annotations even for the DNASE scorer.

Default local annotation URLs match AlphaGenome's upstream organism settings,
GENCODE v46 for hg38 and vM23 for mm10. To override them, supply the three URLs
under `model.annotations.<organism>` using keys `gtf`, `splice_site_starts` and
`splice_site_ends`. These annotations must match the selected genome assembly.
Hosted backends use server-side model resources and require the local reference
genome only for benchmark data preparation and reference allele checking.

Defaults preserve these choices from the script:

- Strict `Tags > 10` filtering.
- Zero-based source positions converted with `Position + 1`.
- The Enformer, Borzoi or Borzoi-tubule ontology matching profile.
- The 14 assay labels used for the published comparison, selected explicitly
  by `assay_elements` in the supplied configurations.
- A 1,048,576 bp interval and DNASE center-mask scorer with width 501 and DIFF_SUM.
- An arithmetic mean across all matching track scores (`tracks_mean`).

`enformer`, `borzoi` and `borzoi_tubule` name ontology matching profiles.
Each uses the AlphaGenome backend and checkpoint selected under `model`.
The historical comparison contains 17,651 observations, 16,792 unique variants
and 14 original assay/cell-type groups after filtering.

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
weight per ontology instead. AG1 scores each unique variant across model tracks.
AG2 scores each unique variant/condition pair and reuses compatible scores
from completed profiles within the same run.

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
File locks protect concurrently prepared datasets and shared resources.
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

### AG2 conditions

The mappings in `configs/cagi5_ag2.yaml` and `configs/all_ag2.yaml`
adapt four skin cell-type identifiers and kidney tubule cells to the composite
ontology condition identifiers used by the v2 API. AG2 inference selects one biological condition
per request. The raw score table retains each track's `imputation_mode` and
normalizes the returned condition identifier to `ontology_curie` for aggregation.

AG2 supports `observed`, `imputed_supported` and `imputed_exploratory` track
modes. CAGI5 defaults to observed tracks. Set `track_mode` for the whole
benchmark or `condition_track_modes` for individual conditions. The reference
condition and returned track counts are validated before or during scoring.

The supplied AG2 CAGI5 entries use the five selected alternative conditions
across the ontology matching profiles:

| Element | Selected condition | Track mode |
| --- | --- | --- |
| F9 | HuH-7 (`EFO:0005384`) | observed |
| HBG1 | Liver erythroblast (`UBERON:0002107_CL:0000765`) | imputed_supported |
| HNF4A | HEK293T (`EFO:0001184`) | observed |
| MSMB | Prostate epithelial cell (`UBERON:0002367_CL:0002231`) | observed |
| ZFAND3 | Pancreas (`UBERON:0001264`) | observed |

The alternatives were selected using the ALL_FOLDS CAGI5 correlations and
then used for both checkpoints. They represent exploratory, benchmark-selected
conditions. The experimental `Cell_Type` field continues to identify the
MPRA assay cell line.

To configure HBG1 specifically:

```yaml
benchmarks:
  hbg1_liver_erythroblast:
    type: cagi5
    config:
      assay_elements: [HBG1]
      locus_to_ontology:
        HBG1: [UBERON:0002107_CL:0000765]
      condition_track_modes:
        UBERON:0002107_CL:0000765: imputed_supported
      scorer:
        requested_output: DNASE
        width: 501
        aggregation_type: DIFF_SUM
```

Use `locus_to_ontology` and `condition_track_modes` to configure other
conditions within the benchmark instances. Historical run manifests record the
exact ontology selections for reproducing individual trials. For model-specific
metadata and condition selection, see the [AlphaGenome API documentation](https://google-deepmind-alphagenome.readthedocs-hosted.com/user_guides/ag1_vs_ag2.html).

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
CUDA_VISIBLE_DEVICES=0 alphabench run --config configs/cagi5_ag1.yaml \
  --resume results/<existing-run-directory>
```

Resume requires matching model, benchmark configuration, and prepared data.
GPU choices may change for local runs. Completed predictions are reused, and
completed score batches are reused for incomplete predictions. A model still
loads in each participating worker.

Hosted runs use the same resume command without GPU selection:

```bash
alphabench run --config configs/cagi5_ag2.yaml \
  --resume results/<existing-run-directory>
```

The model, checkpoint, reference inputs and benchmark settings must match the
original run. Start a new inference run when migrating from 0.2.0 to 0.3.0
because run signatures record the package and scoring configuration. Historical
prediction manifests remain usable for metric recomputation.

Long-running remote jobs can be started within a named `tmux` session.
Detach with Ctrl+B, then D, and reattach with `tmux attach -t <session>` to
view the live benchmark output.

Recompute metrics from a benchmark's saved predictions without loading a model
or accessing the original input/reference files:

```bash
alphabench metrics --result-dir results/<run>/<benchmark-id>
```

## Validation

Run the regression tests in either the local research environment or the
hosted API environment:

```bash
python -m unittest discover -s tests -v
```

Version 0.3.0 was validated on real local GPUs and both hosted APIs, using
both `fold_1` and `all_folds`. Live CAGI5 scoring covered all 14 assays
(42 observations), including the selected AG2 alternative conditions. Live
eQTL scoring used two real variants across all 49 tissues for each backend.

All 25 saved historical CAGI5 profiles reproduced their aggregated predictions
and correlations exactly. Three historical eQTL datasets reproduced their
prediction tables, Feather exports and metrics exactly. Repeated local
inference and historical hosted scores can differ numerically, so these checks
establish saved-score reproducibility and live inference functionality.
The complete historical datasets were replayed from saved model scores.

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
constraints and `validate_model` for loaded-model capabilities. Built-in
benchmarks use `bind_model` to select the scoring adapter for a native model.
Custom benchmarks receive the native model by default, and can use
`alphabench.models.scoring_adapter(model, model_config)` in their own
`bind_model` implementation. The base class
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

suite = load_config(Path("configs/cagi5_ag1.yaml"))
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

For local inference, set `CUDA_VISIBLE_DEVICES` in the shell before launching
this Python script. For hosted inference, select an API config when calling
`load_config`, use the hosted SDK environment and export
`ALPHA_GENOME_API_KEY`. Subsequent benchmarks can reuse the same initialized
model object as long as their backend, checkpoint and reference requirements agree.
