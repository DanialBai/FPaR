# FPaR: Household Fuel Price-at-Risk

## Current study

**Hardship maps from one energy crisis hold in the next only when the fuel repeats** compares the 2021–2022 and January–March 2027 gas-led shocks using a restated 2021 price baseline for 15.9 million homes in England. Local French and US data test how costs and prices reorder neighbourhoods within 88 départements and 677 counties. The release contains the data and code for all five main figures, four supplementary figures and sixteen supplementary tables. [Current study and reproduction instructions](england/)

```bash
python -m pip install -r england/requirements.txt
python england/reproduce.py --verify-only
python england/reproduce.py --recompute
```

## Earlier six-authority preprint

The original six-authority study, **Hidden urban exposure to energy-price shocks: spreading burdens and shifting hotspots**, is archived here with its own data and reproduction commands. It covers Bristol, Manchester, Liverpool, Birmingham, Solihull and Westminster, with 962,869 core properties and 1,754 assessable neighbourhoods. [Preprint, version 1](https://arxiv.org/abs/2610.24388v1)

### Run the six-authority reproduction

Use Python 3.9.21 and the pinned dependencies in an isolated environment. The tested package versions are also recorded in [metadata/environment.json](metadata/environment.json).

```bash
python -m pip install -r requirements.txt
python reproduce.py --verify-only
python reproduce.py --recompute
```

The fast verification checks file hashes, data schemas, geography and published numerical identities, including the income-benchmark counts and sensitivities. The full command regenerates **main Figures 1–6, Supplementary Figures S1–S11 and numerical LaTeX tables**, including Table 1 and the income benchmark in Table S41, then recomputes all fifteen membership transitions, the 1,000-draw group bootstrap profiles and the sixteen residual-income association models. Generated files and reports go to `outputs/reproduced/`.

For figures and tables without the additional bootstrap/model refits, run `python reproduce.py`. For tables and refits without rendering, run `python reproduce.py --tables-only --recompute`. No sibling repository, credentials, data download or running service is used by these commands.

### Contents

| Path | Contents |
|---|---|
| `data/source_data/` | Exact published main-panel and supplementary Source Data CSVs. |
| `data/analysis/` | Additional aggregate inputs required by the original figure/table functions; fitted small-area income parameters. |
| `data/geography/` | The 1,781 public study-area boundaries and the published simplified England locator outline, EPSG:27700. |
| `code/upstream/` | Selected original model, validation and publication code, plus its static registries. |
| `reference/tables/` | Exact table source files included by the manuscript; authored descriptions are kept here alongside computational tables. |
| `metadata/` | Figure mapping, input registry, data inventory, source provenance, canonical run identities, software versions and SHA-256 checksums. |
| `docs/` | Data definitions, original-source access routes, model notes and reproduction scope. |

### Reproduction scope

The public run starts from **aggregate, analysis-ready data**. It reproduces the display and aggregate-analysis layer. The property-level EPC linkage, required-cost reconstruction and income-linked property risk pipeline require the original provider inputs, which are not redistributed in this bundle. Their code and acquisition routes are provided in [docs/upstream_pipeline.md](docs/upstream_pipeline.md) and [docs/third_party_data.md](docs/third_party_data.md).

There are no addresses, postcodes, UPRNs, certificate identifiers or property-level records in the released data. LSOA/MSOA codes identify public statistical areas. Source Data values are already aggregated; they cannot reconstruct the underlying property records.

### Maintaining this release

After reviewed changes to release files, run `python scripts/refresh_metadata.py` and then `python reproduce.py --recompute`. Refresh the validation record from that run, refresh checksums again, and finish with `python reproduce.py --verify-only`. This includes README changes. The manuscript version and synchronization scope are recorded in [metadata/manuscript_snapshot.json](metadata/manuscript_snapshot.json) and [docs/release_20260921.md](docs/release_20260921.md).

## Citation and rights

Cite this repository together with the paper and identify the exact Git commit used. [CITATION.cff](CITATION.cff) contains citation metadata. No DOI or journal publication identifier has been assigned in this release.

See [RIGHTS.md](RIGHTS.md) for author-created material and third-party rights. Git preserves the exact stored bytes to keep checksums stable across Windows and Unix checkouts.

