# Energy price shocks spread household burdens and shift hidden hotspots

Yunfei Bai, Aaron Tesfa Tsion, Raúl Rosales, Barbara Shollock and Wei He

This directory contains the England study of 17 price states across 296 local authorities and 33,755 neighbourhoods. The core sample contains 15,890,923 gas- or electricity-eligible properties. Local rankings use 32,398 assessable neighbourhoods. The public analysis starts from neighbourhood, authority and regional aggregates.

## Reproduce the figures and Table 1

From the root of a full FPaR checkout, run the following commands in a Python 3.13 environment.

```bash
python -m pip install -r england/requirements.txt
python england/reproduce.py --verify-only
python england/reproduce.py
```

The first reproduction command verifies the release checksums and recalculates every cell of Table 1 from the neighbourhood aggregates and regional category totals. The second also writes Figures 1–7 and Supplementary Figures 1–5 as PDF and PNG, and Table 1 as CSV and LaTeX, to `outputs/england/`. Use `--output DIRECTORY` to select a different destination. Reproduction runs offline.

The submitted figures use Arial. Figures 1–6 and Supplementary Figures 1–5 used Matplotlib 3.10.6. Figure 7 used Matplotlib 3.9.4, which places some lettering slightly differently. To reproduce the original rendering of all twelve figures, install the repository's root `requirements.txt` in a second Python 3.9 environment and pass that interpreter to the England command. On the study platform these settings reproduce all 24 submitted PDF and PNG files byte for byte.

```bash
python england/reproduce.py --figure-7-python /path/to/python3.9
```

## Figure and table data

| Figure or table | Principal public inputs under `england/data/` |
| --- | --- |
| Fig. 1 | `extension/price-surface-by-region.csv`, `extension/regional-tabulations.csv` and the regional tariff tables |
| Fig. 2 | `extension/neighbourhood-extension.parquet` and the baseline fifths and burden transitions in `extension/regional-tabulations.csv` |
| Fig. 3 | `primary/neighbourhood-aggregates.parquet` and official neighbourhood rates and household counts in `derived/official-rule-neighbourhoods.csv` |
| Fig. 4 | Neighbourhood classifications, `derived/authority-outlines.gpkg`, the shared case-area boundaries and `derived/moran-by-authority.csv` |
| Fig. 5 | `derived/regional-profiles.csv` and `derived/housing-profile-standard-deviations.csv`. The latter gives the across-neighbourhood standard deviations used to scale panel a. |
| Fig. 6 | Primary and extension neighbourhood aggregates and `derived/electricity-transition-profiles.csv`. The latter gives the group means and whole-MSOA bootstrap intervals in panel d. |
| Fig. 7 | Primary and extension aggregates, `extension/england-reference-tariff.csv`, `derived/assembled-systems-matched.csv`, `derived/other-systems.csv` and `derived/other-system-units.csv` |
| Table 1 | Primary and extension neighbourhood aggregates, regional category totals and official neighbourhood household counts. The submitted values are in `derived/table-1-regions.csv`. |
| Supplementary Figs. 1–5 | Neighbourhood exposure and prices, regional category totals, case-area boundaries, `derived/state-composition.csv` and the official-rule run in `official_rule/` |

The case-area LSOA boundaries and earlier regional prices have the same values as the inputs to the nationwide run and are shared with the six-authority study. [Case-area boundaries](../data/geography/study_lsoa.gpkg) · [Regional prices](../data/analysis/dynamic/regional_price_spine.csv)

## Data sources

- The primary and extension Parquet files contain aggregates by Lower layer Super Output Area (LSOA). The upstream calculation links Energy Performance Certificates to geography, required energy costs and small-area income distributions. The EPC certificate window closes on 30 June 2026. Official fuel-poverty rates and household counts refer to 2024. [EPC, ONS and DESNZ sources](../docs/third_party_data.md)
- The national authority outlines use the ONS December 2021 LSOA BGC V5 boundaries in British National Grid coordinates. Contains OS data © Crown copyright and database right. Contains National Statistics data © Crown copyright and database right. [ONS source service](https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BGC_V5/FeatureServer)
- The October–December 2026 and January–March 2027 Direct Debit tariffs come from Ofgem's Annex 9 workbooks v1.11 and v1.12. The extracted regional unit rates and standing charges are in `data/tariffs/`. [Ofgem default tariff cap levels](https://www.ofgem.gov.uk/energy-regulation/domestic-and-non-domestic/energy-pricing-rules/energy-price-cap/energy-price-cap-default-tariff-levels)
- The U.S. comparison uses 2020–2024 American Community Survey tract tables B25040, B25024 and B19080. The French comparison uses 2023 census housing tables and 2021 Filosofi income statistics for IRIS and undivided communes. Public unit and system tables identify statistical areas. The price responses use matches to English neighbourhoods. [U.S. Census Bureau](https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/) · [INSEE housing](https://www.insee.fr/fr/statistiques/9061333) · [INSEE income](https://www.insee.fr/fr/statistiques/8229323)

## Upstream computation

The public run reads the published Moran statistics, housing profiles, bootstrap intervals and assembled-system draws. The `code/` directory also contains the routines used to calculate them. Property-level linkage, required-cost reconstruction and detailed housing-category counts stay with the authorised study inputs. The two extra figure-profile files can be regenerated from the full extension with `code/export_figure_profiles.py`.

On CREATE the study directory has `raw/`, `intermediate/`, `results/` and `code/` subdirectories. The original calculation used Python 3.9, pandas 2.2.3, NumPy 2.0.1, SciPy 1.13.1 and PyArrow 20. Set `FUEL_RISK_ROOT` to the run directory and `FUEL_RISK_PYTHON` to the cluster interpreter. With the provider inputs and shared modelling modules in place, `bash code/submit.sh` runs the primary analysis. `bash code/submit_extension.sh` runs the reference calculation, 296 authority calculations and the extension aggregation. `code/submit_extension_parallel.sh` runs the authority stage with 12 workers. `code/official_rule.py` computes the neighbourhood estimates for Supplementary Fig. 5. The data retrieval scripts accept a project path and verify the result digests. [Shared modelling modules](../code/upstream/scripts/) · [Income-fitting modules](../code/upstream/scratch/mqd_independent_v1/) · [Upstream input guide](../docs/upstream_pipeline.md)

For a full local analysis tree, `FUEL_RISK_ANALYSIS_ROOT` selects its original inputs, including the full England extension, ONS lookup and geographies. The supplementary table generator and the association model refit use those inputs. To rebuild the U.S. input from the Census Bureau Summary File, run `python -I england/code/build_acs5_tract_csv.py RAW_DIR OUT_CSV`. The original preparation script reads B25040, B19080, B19013, B25024 and B25003. `other_systems.py` reads the combined tract table and the two INSEE files. Leave `FUEL_RISK_ANALYSIS_ROOT` unset for the public reproduction command. The repository rights statement applies to both releases. [Rights and attribution](../RIGHTS.md)
