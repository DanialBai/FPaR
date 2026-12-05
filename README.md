# FPaR: Household Fuel Price-at-Risk

## Study overview

**Hidden heating hardship in energy price crises** compares England’s 2021–2022 and January–March 2027 gas-led price shocks with single-fuel stresses on the same 15.9 million homes. It tests how fuel prices change the ranking of neighbourhoods in 294 English authorities, 88 French départements and 677 US counties, and how the order and performance of heat-pump conversions change exposure. The price comparison uses Eurostat and US Energy Information Administration household prices from 2021 onward. The public data and code reproduce the six main figures, main Table 1, nine supplementary figures and twenty supplementary tables. [Study data and reproduction instructions](england/)

```bash
python -m pip install -r england/requirements.txt
python england/reproduce.py --verify-only
python england/reproduce.py --recompute
```

## Six English urban case studies

The repository provides a detailed neighbourhood-level analysis of household fuel price risk in six English urban areas (Bristol, Manchester, Liverpool, Birmingham, Solihull and Westminster).

### Reproduce the case studies

Use Python 3.9.21 and the pinned dependencies in an isolated environment. The tested package versions are also recorded in [metadata/environment.json](metadata/environment.json).

```bash
python -m pip install -r requirements.txt
python reproduce.py --verify-only
python reproduce.py --recompute
```

The fast check verifies file hashes, data schemas, geography and numerical results for the six cases. The full command regenerates the case-study figures and tables and recalculates all fifteen membership transitions, the 1,000-draw group bootstrap profiles and the sixteen residual-income association models. Generated files and reports go to `outputs/reproduced/`.

For figures and tables without the additional bootstrap/model refits, run `python reproduce.py`. For tables and refits without rendering, run `python reproduce.py --tables-only --recompute`. No sibling repository, credentials, data download or running service is used by these commands.

### Contents

| Path | Contents |
|---|---|
| `data/source_data/` | Source data for the case-study figures and supplementary panels. |
| `data/analysis/` | Additional aggregate inputs required by the original figure/table functions; fitted small-area income parameters. |
| `data/geography/` | The 1,781 public study-area boundaries and the published simplified England locator outline, EPSG:27700. |
| `code/upstream/` | Selected original model, validation and publication code, plus its static registries. |
| `reference/tables/` | Reference tables for the six case studies, including descriptions and calculated results. |
| `metadata/` | Figure mapping, input registry, data inventory, source provenance, canonical run identities, software versions and SHA-256 checksums. |
| `docs/` | Data definitions, original-source access routes, model notes and reproduction scope. |

### Reproduction scope

The public run starts from **aggregate, analysis-ready data**. It reproduces the display and aggregate-analysis layer. The property-level EPC linkage, required-cost reconstruction and income-linked property risk pipeline require the original provider inputs, which are not redistributed in this bundle. Their code and acquisition routes are provided in [docs/upstream_pipeline.md](docs/upstream_pipeline.md) and [docs/third_party_data.md](docs/third_party_data.md).

There are no addresses, postcodes, UPRNs, certificate identifiers or property-level records in the released data. LSOA/MSOA codes identify public statistical areas. Source Data values are already aggregated; they cannot reconstruct the underlying property records.

### Maintaining this release

After reviewed changes to release files, run `python scripts/refresh_metadata.py` and then `python reproduce.py --recompute`. Refresh the validation record from that run, refresh checksums again, and finish with `python reproduce.py --verify-only`. This includes README changes. The version and scope of the case-study files are recorded in [metadata/manuscript_snapshot.json](metadata/manuscript_snapshot.json) and [docs/release_20260921.md](docs/release_20260921.md).

## Citation and rights

Cite the archived data and code for version `2026-12-05` alongside the accompanying paper. [Version DOI 10.5281/zenodo.24869879](https://doi.org/10.5281/zenodo.24869879) · [Citation metadata](CITATION.cff)

See [RIGHTS.md](RIGHTS.md) for author-created material and third-party rights. Git preserves the exact stored bytes to keep checksums stable across Windows and Unix checkouts.

