# FPaR: Household Fuel Price-at-Risk

Data and code for **Price shocks spread high energy burden far beyond urban fuel-poverty hotspots**, by Yunfei Bai, Aaron Tesfa Tsion, Raúl Rosales, Barbara Shollock and Wei He.

This minimal reproduction bundle corresponds to Paper 1 on **13 September 2026**. It covers Bristol, Manchester, Liverpool, Birmingham, Solihull and Westminster: 962,869 core gas/electricity properties, 1,781 LSOAs and 1,754 assessable LSOAs. It includes the corrected July–September 2026 (S6c) tariffs and the fifteen-state hidden-membership analysis.

## Run the public reproduction

Use Python 3.9.21 and the pinned dependencies in an isolated environment. The tested package versions are also recorded in [metadata/environment.json](metadata/environment.json).

```bash
python -m pip install -r requirements.txt
python reproduce.py --verify-only
python reproduce.py --recompute
```

The fast verification checks file hashes, data schemas, geography and published numerical identities. The full command regenerates **main Figures 1–6, Supplementary Figures S1–S11 and numerical LaTeX tables**, including Table 1, then recomputes all fifteen membership transitions, the 1,000-draw group bootstrap profiles and the sixteen residual-income association models. Generated files and reports go to `outputs/reproduced/`.

For figures and tables without the additional bootstrap/model refits, run `python reproduce.py`. For tables and refits without rendering, run `python reproduce.py --tables-only --recompute`. No sibling repository, credentials, data download or running service is used by these commands.

## Contents

| Path | Contents |
|---|---|
| `data/source_data/` | Exact published main-panel and supplementary Source Data CSVs. |
| `data/analysis/` | Additional aggregate inputs required by the original figure/table functions; fitted small-area income parameters. |
| `data/geography/` | The 1,781 public study-area boundaries and the published simplified England locator outline, EPSG:27700. |
| `code/upstream/` | Selected original model, validation and publication code, plus its static registries. |
| `reference/tables/` | Exact table source files included by the manuscript; authored descriptions are kept here alongside computational tables. |
| `metadata/` | Figure mapping, input registry, data inventory, source provenance, canonical run identities, software versions and SHA-256 checksums. |
| `docs/` | Data definitions, original-source access routes, model notes and reproduction scope. |

The source names retain their original asset stems. In particular, `fig_03_parametric_price_response` is **Figure 1**, and `fig_05_associative_structure` is **Figure 6**. [The figure index](metadata/figure_index.json) is authoritative. The removed architecture schematic and obsolete figure exports are excluded.

Identical input files are reused through [the input registry](metadata/reproduction_inputs.json), avoiding duplicate data copies. The full figure/table functions are retained so the publication calculations remain inspectable.

## Reproduction scope

The public run starts from **aggregate, analysis-ready data**. It reproduces the display and aggregate-analysis layer. The property-level EPC linkage, required-cost reconstruction and income-linked property risk pipeline require the original provider inputs, which are not redistributed in this minimal bundle. Their code and acquisition routes are provided in [docs/upstream_pipeline.md](docs/upstream_pipeline.md) and [docs/third_party_data.md](docs/third_party_data.md).

There are no addresses, postcodes, UPRNs, certificate identifiers or property-level records in the released data. LSOA/MSOA codes identify public statistical areas. Source Data values are already aggregated; they cannot reconstruct the underlying property records.

The archived v1 price layer documents the original historical pipeline. **Current S6c rates come from price-spine v2, and primary S6c outcomes come from the price-space revision.** Other archived S6c sensitivities have not been corrected. The 182-area reference hidden group remains fixed for reference-group analyses; price-specific P90 classes are separate estimands.

FPaR measures deterministic exposure under stated prices. High-burden property shares are not observed household prevalence; entry/exit are classification changes, not household transitions or intervention effects. Paper 2 is outside this repository.

## Citation and rights

Cite this repository together with the paper and identify the exact Git commit used. [CITATION.cff](CITATION.cff) contains citation metadata. No DOI or journal publication identifier has been assigned in this release.

See [RIGHTS.md](RIGHTS.md) for author-created material and third-party rights. Git preserves the exact stored bytes to keep checksums stable across Windows and Unix checkouts.

