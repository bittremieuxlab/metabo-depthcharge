---
name: metabo-depthcharge
description: How to use and extend the metabo-depthcharge Python package (import name metabo_depthcharge) for MS/MS metabolomics deep learning. It covers spectrum and molecule datasets on HF Datasets/Arrow, fingerprints and molecular graphs, adduct/metadata encoding, peak subformula assignment, depthcharge-based spectrum encoders, molecule encoders (MLP, GCN, D-MPNN), and the vendored MIST-CF formula predictor. Load before writing or reviewing code that imports metabo_depthcharge, building spectrum/molecule datasets with it, training or predicting with mist_cf, or editing the package itself.
---

# metabo-depthcharge

A library of building blocks for models that connect tandem mass spectra (MS/MS) to molecules,
for example spectrum-to-structure retrieval or fingerprint prediction. It supplies data handling
and encoders. It has no training loop, loss or retrieval script: those live in the project that
uses it.

The source of truth is the docstrings. `docs/quickstart.md` contains AI-generated placeholder
snippets with known errors (e.g. `MoleculeToMorgan(n_bits=...)`, `Spectrum(precursor_mz=...)`,
`MoleculeDataset.from_tsv`). Check signatures with `help(...)` or in the source, never from
the quickstart.

## Map of the package

| Subpackage | What it holds | Key names |
|---|---|---|
| `spec` | One spectrum at a time: preprocessing, adducts, metadata encoding, subformulae | `Spectrum`, `Trimmer`, `PeakFilter`, `Normalizer`, `CollapseSteppedCE`, `SequentialPreprocessor`, `DefaultSpectrumProcessor`; `spec.adducts` (`ADDUCT_VOCAB`, `encode_adduct`, `mz_to_neutral_mass`, `neutral_mass_to_mz`); `spec.metadata_parsers` (`METADATA_FIELDS`, `METADATA_PARSERS`, `encode_instrument`, ...); `spec.subformulae` (`formula_to_dense`, `assign_peak_subformulae`) |
| `chem` | One molecule at a time: identity, representations, similarities, graphs | `Molecule`; `MoleculeToMorgan/Rdkit/MACCS/Biosynfoni/MAP4` (fingerprints), `MoleculeToChemBERTa/MolFormer/SAFEGPT` (HF embeddings), `MoleculeToGraph`; `BinaryTanimoto`, `CountTanimoto`, `CosineSimilarity`, `MCESDistance`; `chem.graphs` (`featurize`, `pack`, `gather`, `collate`, `save`, `load`) |
| `datasets` | Torch `Dataset`s backed by Arrow tables (HF Datasets) | `SpectrumDataset`, `MoleculeDataset` |
| `encoders` | `nn.Module`s | `SpectrumEncoder`, `PeakEncoder`, `MetadataEncoder`, `SubformulaEncoder`; `MolMLP`, `MultiMolMLP`, `GraphMolEncoder` (GCN), `BondMolEncoder` (D-MPNN); `AttnAggregator`, `ResidualNetwork`, `GrowableEmbedding` |
| `mist_cf` | Vendored, modified MIST-CF (Goldman et al. 2023, MIT): predicts a spectrum's molecular formula and adduct | CLI modules: `preprocessing.01..04`, `fast_form_score.train`, `mist_cf_score.train`, `mist_cf_score.predict_mgf`; `common.chem_utils` |

`mist_cf` is excluded from ruff and keeps its upstream code style. `spec.subformulae` and
`encoders.SubformulaEncoder` reuse its element table and formula featurizers.

## How the pieces connect

```
MGF ──SpectrumDataset.from_mgf(metadata=[...], processor=..., save_to=dir)──> Arrow dir
          │  metadata strings are encoded to ints/floats at build time (METADATA_PARSERS)
          ├─ .add_subformulae("gt",   source=formulas.tsv, save_to=dir)  # known formula+adduct
          ├─ .add_subformulae("pred", source=mist_cf_top1.tsv, save_to=dir)  # predicted
          ▼
SpectrumDataset.from_disk(dir, subformulae_name="gt")
          ▼  DataLoader(collate_fn=SpectrumDataset.collate)
batch = {mz, intensity, mask, precursor_mz, metadata: {...}, subformulae: {form_vec, parent_form_vec}, <other cols>}
          ▼
SpectrumEncoder(subformula_encoder=SubformulaEncoder(d), metadata_encoder=MetadataEncoder(d, fields))
    (batch["mz"], batch["intensity"], batch["precursor_mz"],
     subformulae=batch.get("subformulae"), metadata=batch.get("metadata"))  ->  (B, d) or tokens + mask

SMILES CSV ──MoleculeDataset.from_csv(properties=[...], save_to=dir)──> Arrow dir
          ├─ .standardize(...)                        # optional, rewrites smiles
          ├─ .add_representations({"morgan": None, ...})   # fingerprint/embedding columns
          └─ .add_graphs()                            # graph columns + packed graph table
          ▼  DataLoader(collate_fn=MoleculeDataset.collate)  or  ds.gather_graphs(row_ids)
ds.get_molmlp(["morgan"], n_blocks)(batch["morgan"])           -> (B, d)
GraphMolEncoder / BondMolEncoder(channels, dropout, d)(batch["graph"])  -> (B, d) or per-atom tokens + mask
```

The two branches meet in your model, e.g. as a dual encoder scored by cosine similarity.

When formulae are unknown at inference time, run `python -m
metabo_depthcharge.mist_cf.mist_cf_score.predict_mgf`. It writes `formatted_output.tsv` with
columns `spec, cand_form, scores, cand_ion, parentmasses, rank`. To feed `add_subformulae`, keep
`rank == 1` and reindex to the dataset's row order, filling spectra without a prediction with an
empty formula. The source must have exactly one row per spectrum, in dataset order.

## Recipes

```python
from metabo_depthcharge.spec import DefaultSpectrumProcessor
from metabo_depthcharge.datasets import SpectrumDataset, MoleculeDataset
from metabo_depthcharge.encoders import SpectrumEncoder, SubformulaEncoder, MetadataEncoder

# Spectra: build once, persist, reload.
ds = SpectrumDataset.from_mgf(
    "train.mgf",
    metadata=["adduct", "collision_energy", "instrument_type"],
    precursor_mz_field="pepmass",          # or e.g. "precursor_mz"; MGF keys are lowercased
    processor=DefaultSpectrumProcessor,    # trim to 0-2000 m/z, top 128 peaks, max-normalize
    save_to="data/train_spectra", tmp_dir="/scratch/tmp",
)
ds = ds.add_subformulae("gt", source="train_formulae.tsv", ppm=10, num_workers=8,
                        save_to="data/train_spectra_sf")
ds = SpectrumDataset.from_disk("data/train_spectra_sf", subformulae_name="gt")

d = 512
enc = SpectrumEncoder(d_model=d, n_layers=8, pool="attention",
                      subformula_encoder=SubformulaEncoder(d),
                      metadata_encoder=MetadataEncoder(d, ["adduct", "collision_energy", "instrument_type"]))

# Molecules.
mols = MoleculeDataset.from_csv("pool.tsv", sep="\t", smiles_column="smiles",
                                properties=["inchikey_2d", "formula", "exact_mass"],
                                num_proc=16, save_to="data/pool")
mols = mols.add_representations({"morgan_count": None}, num_proc=16, save_to="data/pool_fp")
mol_enc = mols.get_molmlp(["morgan_count"], n_blocks=2, d_model=d)  # derives count normalization
```

To score a large candidate pool against a graph encoder, call `add_graphs(save_to=...)` once.
The packed table is saved as `graph_table.pt` beside the dataset and reloaded by `from_disk`.
Then batch candidates with `ds.gather_graphs(torch.tensor(row_ids))`, which takes two
index-selects and no per-molecule Python loop. Repeated row ids are fine.

## Rules and best practices

**Datasets**
- Construct only through `from_mgf` / `from_list` / `from_csv` / `from_disk`. `__init__` raises.
  Builders are expensive, so pass `save_to=` and reload with `from_disk`. Each `add_*` /
  `standardize` / `filter` / `select` returns a **new** dataset and never mutates the old one.
- `add_*` / `standardize` may save to the directory the dataset was loaded from, which updates
  it in place. Use a new directory when the previous version must stay reproducible.
- On clusters, pass `tmp_dir=` to every builder. The default `$TMPDIR` is often unset or a small
  tmpfs, and the build's transient Arrow cache can be large.
- `processor=` is baked in at build time: use it for deterministic, expensive steps. `transform=`
  runs on every `__getitem__`: use it for cheap or stochastic augmentation.
- Datasets are torch-formatted, so `ds.ds[col]` converts every row to tensors and is slow for
  whole-column work. Use `ds.col_to_numpy(col)`, which honours `filter`/`select` indices.
- `MoleculeDataset` stores binary and count fingerprints sparsely (index lists, plus
  `<name>_values` for counts). `collate` densifies them per batch. Don't read the raw columns
  as dense vectors.
- `add_subformulae(source=...)` matches rows **by position**, not by id. The source must have
  the same length and order as the dataset, or every assignment is silently wrong.
- With several subformula sets on disk, load with `subformulae_name=`. Otherwise `collate`
  returns a dict keyed by set name, which `SpectrumEncoder` cannot consume.
  `drop_peaks_without_subformula=True` keeps only explained peaks. `adduct_from_subformula=True`
  feeds the set's adduct to `MetadataEncoder`, e.g. a predicted adduct at inference time.
- Peak subformulae (`assign_peak_subformulae`, and mist_cf's `assign_subforms`) let a peak carry
  the adduct **or a plain proton** gained/lost (`chem_utils.fragment_ions`): NH4+, formate and
  Cl- adducts mostly shed before fragmenting. On a tie the plain-proton reading wins.
  `add_subformulae` stores which carrier matched in `{name}_subformula_carrier` (int8 per peak:
  1 = plain proton, 2 = the adduct, 0 = no subformula; `spec.subformulae.carrier_ion` gives the
  ion, `carriers(adduct)` the options); `collate` adds it as `subformulae["carrier"]`. Subformula
  RDBE must lie in `[min(0, parent), parent + 2]` (`chem_utils.rdbe_window`). Sets built before
  this rule (2026-12) put the adduct on every peak and only required RDBE >= 0.
- Stored m/z is float64, but `collate` and `transform` hand out float32 (about 0.06 ppm at
  m/z 1000). Do exact-mass arithmetic on the Arrow column, not on batches.

**Molecules and chemistry**
- `Molecule` equality and hashing use `inchikey_2d` (connectivity only), so stereoisomers and
  charge variants collide in sets and dicts. Use `.inchikey` for stereo-sensitive identity.
- `Molecule.standardize()` **removes stereochemistry by default** (`remove_stereo=True`) and
  always strips counterions (`FragmentParent`). Opt out explicitly when stereo matters.
- SMILES parsing is lenient: relaxed sanitization emits a warning rather than an error. Watch
  for those warnings in data pipelines.
- Use canonical SMILES (`.canonical_smiles`, or `standardize`) as lookup keys and when building
  graph tables. Exact-string joins on raw SMILES miss matches silently.
- `MCESDistance` solves an ILP per pair and is slow. Use `.lower_bound` / `.lower_bound_pairwise`
  (solver-free) for screening or large matrices, set `timeout=` for exact runs, and
  `n_jobs=-1` uses every CPU.
- Neural representations (`chemberta`, `molformer`, `safegpt`) download HF models and run
  in-process regardless of `num_proc`. Pass `{"device": "cuda"}` through
  `add_representations`.

**Vocabularies and checkpoints**
- `ADDUCT_VOCAB`, `INSTRUMENT_TYPES`, `ION_ACTIVATION_METHODS` and `IONIZATION_METHODS` are
  **append-only**: index 0 means unknown, and each entry's index is its 1-based position. Never
  reorder or remove entries. Add aliases to the `_..._ALIASES` dicts, not as new entries.
  `MetadataEncoder` uses `GrowableEmbedding`, so checkpoints trained on a shorter vocabulary
  still load, with the new rows left untrained.
- `mist_cf.common.chem_utils.ION_LST` is a **separate** adduct list with its own order and
  0-based indices. It is a one-hot inside the MIST-CF model input. Appending to it changes the
  input width, so older mist_cf checkpoints stop loading. A checkpoint can be widened exactly
  by inserting zero weight columns at the new adducts' positions in
  `xformer.formula_encoder.input_layer.weight`, or retrained. Never map indices between the
  two adduct lists. Convert through the adduct string.
- Adduct mass math (`mz_to_neutral_mass`, `neutral_mass_to_mz`) handles multimers (`[2M+...]`)
  and multiply charged ions. Use these functions, never hand-rolled proton arithmetic.

**mist_cf (formula prediction)**
- Retraining pipeline: `01_prepare_mgf` → `02_create_decoy_label` → `03_create_pred_label` →
  `04_create_subformulae_assignment` → `mist_cf_score.train` → `mist_cf_score.predict_mgf`.
  It needs a ground-truth formula for every training spectrum. Step 04 accepts
  `--start-idx/--end-idx` for array jobs.
- Step 04 and `predict_mgf` record, per peak, the ion that matched (`"ions"`, the adduct or the
  plain proton), and the model reads it as a per-peak one-hot. Subformulae and checkpoints built
  before 2026-12 used the adduct for every peak: rebuild step 04 and retrain, don't mix them.
- Train and predict with the **same adduct set**: `--adducts` in step 02 and in `predict_mgf`.
  A model trained with `--known-adduct` must also predict with `--known-adduct`.
- Precursor m/z quality dominates accuracy: roughly 0.1 top-1 per ppm of precursor error.
  `--resample-precursor-mz` (step 02) trains on theoretical masses with simulated instrument
  noise. Use it when stored precursors are rounded or theoretical. At evaluation time, feed
  precursors with realistic error, not exact theoretical masses, or accuracy is overstated.
- The decomposition element budget (`--elements`) is a hard ceiling: a true formula outside it
  can never be predicted. Check coverage on your data first (snippet in
  `docs/tutorials/mist_cf/fast_filter.md`). The fast filter (`--fast-model`) should match your
  formula distribution.
- `--benchmark` scores against `--benchmark-formula-field/--benchmark-adduct-field` without
  affecting candidate generation. Use it only on held-out spectra.

## Working on the package itself

- Setup: `uv sync --extra dev`, then `uv run pre-commit install` (ruff and pytest on commit).
- Tests: `uv run pytest tests/`. They mirror the source tree (`tests/spec`, `tests/chem`,
  `tests/datasets`, `tests/encoders`). Add a test next to any behaviour you change.
- Lint and format: `uv run ruff check --fix . && uv run ruff format .` (line length 88, py310
  target).
- Docs: Sphinx with MyST and numpy-style docstrings. Public names are listed in
  `docs/api/*.rst`, so add new public classes and functions there and to the subpackage
  `__init__` / `__all__`. Build with `uv run sphinx-build -b html docs docs/_build/html`.
- Keep new code small and reuse existing machinery: `METADATA_PARSERS` for a new metadata
  field, the `_REP_INFO` registry in `datasets/molecules.py` for a new representation (it
  declares kind `binary`/`count`/`dense` and size), and `chem.graphs` for graph features.
- When a change alters numerical behaviour (preprocessing, subformula assignment, encoders),
  compare outputs before and after on real data, not only unit tests. Downstream checkpoints
  depend on it.
- This file ships inside the package at `metabo_depthcharge/skill/SKILL.md`. Update it when
  the API or the conventions above change.
