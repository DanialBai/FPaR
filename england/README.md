# Hardship maps from one energy crisis hold in the next only when the fuel repeats

Yunfei Bai, Aaron Tesfa Tsion, Raúl Rosales, Barbara Shollock and Wei He

This release accompanies the heat-pump conversion manuscript of 2 December 2026. It prices heating, hot water and lighting for 15,890,923 English homes at April–September 2021 regional tariffs, then applies the 2021–2022 and January–March 2027 price shocks to the same housing and income baseline. Coverage spans 296 authorities and 33,755 neighbourhoods. Local hotspot rankings use 32,398 assessable neighbourhoods. The cross-country analysis ranks neighbourhoods within 294 English authorities, 88 metropolitan French départements and 677 US counties with at least 20 eligible neighbourhoods apiece.

## Reproduce the paper

From the repository root, use Python 3.13 and the pinned environment. The public reproduction runs offline from aggregate records.

```bash
python -m pip install -r england/requirements.txt
python england/reproduce.py --verify-only
python england/reproduce.py --recompute
```

`--verify-only` checks the release files, reconstructs English hotspot membership, reranks French and US neighbourhoods within every system, recalculates heat-pump exposure and neighbourhood turnover, and checks the numerical rows of all 17 supplementary tables against the final manuscript. `--recompute` also recalculates the English scenario summaries, income and price sensitivities, authority outcomes and turnover curves before drawing the figures. Running without either flag redraws the figures with the archived English summaries and performs the same table and country checks.

The output directory defaults to `outputs/england/`. It contains Figures 1–6 and Supplementary Figures 1–4 as PDF and PNG, and the 17 supplementary tables as LaTeX in manuscript order. The paper's table layouts and captions are applied once the calculated rows agree. To include a table in LaTeX, load `booktabs`, `tabularx`, `array`, `graphicx` and `textcomp`, and input `supplementary-tables/table-values.tex` once. Use `--output DIRECTORY` for another destination.

The original artwork uses Arial. Figure 5a was typeset separately with Matplotlib 3.9.4. For its original lettering, install the root `requirements.txt` in a second Python 3.9 environment, then pass that environment’s interpreter to the main Python 3.13 command. The figures use the same plotted data in both modes.

```bash
python england/reproduce.py --recompute --panel-a-python /path/to/python3.9
```

## Figures and tables

| Item | What to reproduce | Principal inputs under `data/` |
| --- | --- | --- |
| Figure 1 | Who crosses the high-burden threshold at the two gas-led shocks and under other price combinations | `extension/england-reference-tariff.csv`, `extension/regional-tabulations.csv`, `summaries/price_surface_england.csv` |
| Figure 2 | Hotspots shared, new or dropped in 2027, geography and the comparison with the official fuel-poverty rule | `primary/neighbourhood-aggregates.parquet`, `derived/authority-summary.csv`, `derived/authority-outlines.gpkg`, `derived/official-rule-neighbourhoods.csv` |
| Figure 3 | Turnover as the relative fuel price changes, neighbourhood membership and profiles | `summaries/turnover_2021_basis.csv`, primary neighbourhood data, `derived/electricity-transition-profiles.csv` |
| Figure 4 | Burden thresholds, baseline components and regional housing profiles | `extension/neighbourhood-extension.parquet`, `derived/regional-profiles.csv`, `derived/housing-profile-standard-deviations.csv`, `summaries/v1_results.json` |
| Figure 5 | Predicted and reranked turnover, observed price moves, and which heating groups the shocks reach in each country | `summaries/england_systems.csv`, `summaries/england_turnover_curve.csv`, `france/results/`, `us/results/` |
| Figure 6 | High-burden reach as houses convert to heat pumps, gas-to-electricity price pass-through and turnover of the most exposed quarter | `electrification/` national counts and neighbourhood burden components, and the England reference tariff |
| Supplementary Figures 1–4 | Neighbourhood maps for the six English urban case studies (Supplementary Figure 1), the official-rule comparison, exposure distributions and cross-country turnover gradients | Case-area boundaries, `official_rule/`, `extension/regional-tabulations.csv`, local system records. [Detailed case studies](../README.md#six-english-urban-case-studies) |
| Supplementary Tables 1–7 | Tariffs, 17 price states, changes in membership, sensitivity, hidden counts and fixed groups | `primary/`, `extension/`, `derived/` |
| Supplementary Tables 8–12 | Income pairing, relative-price turnover, critical multipliers, housing profiles and block contributions | `sensitivity/`, `summaries/`, `derived/` |
| Supplementary Tables 13–14 | Cross-country system results and cost-share groups | Country system records |
| Supplementary Table 15 | High-burden shares by conversion fraction, seasonal performance and tariff | `electrification/national-tabulations.csv` |
| Supplementary Tables 16–17 | English sample coverage and baseline restatement | English neighbourhoods and `sensitivity/national-restatement.csv` |

**How to read Figure 5a.** Each point is a local housing system. Its axes show predicted turnover and turnover calculated by reranking neighbourhoods for the same shock. Supplementary Table 13 reports their Pearson correlation across systems. Figure 2a uses “New” for the 320 English hotspots entering in 2027 and “Dropped” for the 306 leaving since the earlier crisis.

## Data sources

- **England.** The upstream calculation combines Energy Performance Certificates through 30 June 2026, small-area incomes, 2024 official fuel-poverty rates, and Ofgem unit rates and standing charges. `data/tariffs/s0_multiregister.csv` contains the regional baseline inputs for off-peak electricity. The DESNZ metered gas comparison is in `data/sensitivity/metered-gas.json`. The shared case-area boundaries and English authority outlines use the ONS December 2021 LSOA BGC V5 geography. Contains OS data © Crown copyright and database right. Contains National Statistics data © Crown copyright and database right. [EPC, ONS and DESNZ source guide](../docs/third_party_data.md) · [Ofgem tariff cap levels](https://www.ofgem.gov.uk/energy-regulation/domestic-and-non-domestic/energy-pricing-rules/energy-price-cap/energy-price-cap-default-tariff-levels) · [ONS boundary service](https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BGC_V5/FeatureServer)
- **France.** Five-use required energy from existing-dwelling DPE certificates is priced at the French tariffs and paired with the 2021 Filosofi first income decile. IRIS statistical areas form the neighbourhoods. The public files contain 13,627 neighbourhoods in the 88 retained départements, system and group summaries, sample counts and the price assumptions. [ADEME certificates](https://data.ademe.fr/datasets/dpe03existant) · [IRIS geography](https://public.opendatasoft.com/explore/dataset/georef-france-iris) · [INSEE income](https://www.insee.fr/fr/statistiques/8229323) · [Regulated electricity tariffs](https://www.data.gouv.fr/datasets/historique-des-tarifs-reglementes-de-vente-delectricite-pour-les-consommateurs-residentiels) · [Regulated gas tariffs](https://www.data.gouv.fr/datasets/historique-des-tarifs-reglementes-de-vente-de-gaz-naturel-pour-les-consommateurs-residentiels) · [CRE gas reference price](https://www.cre.fr/documents/open-data/construction-du-prix-repere-de-vente-de-gaz-de-la-cre.html)
- **United States.** The 2022 DOE LEAD Tool provides tract-level household counts, income and whole-bill electricity and gas spending. The primary comparison uses households below 30% of area median income, with 60,298 retained tracts across 677 counties. The alternative income definitions and state-level EIA price moves are included. [DOE LEAD data](https://data.openei.org/submissions/6219) · [EIA electricity sales and revenue](https://www.eia.gov/electricity/data/eia861m/) · [EIA residential gas prices](https://www.eia.gov/dnav/ng/ng_pri_sum_a_EPG0_PRS_DMcf_m.htm)

## Heat-pump conversion

The CREATE run covers 15,890,923 homes in 296 English authorities. The conversion pool contains 10,574,866 gas-heated houses and bungalows. The model retains the same delivered heat and income, uses boiler efficiency 0.90 and evaluates seasonal performance factors of 2.5, 2.8 and 3.5. The central case samples conversion shares of 0, 10, 25, 50, 75 and 100% within authorities. Gas-heated flats and maisonettes retain their boilers.

The three national CSV files in `data/electrification/` contain heating-group counts and sums by tariff and conversion scenario, paired conversion effects, and housing-stock summaries. The neighbourhood Parquet contains one row per assessable neighbourhood and conversion scenario (32,398 areas × ten scenarios). The three baseline burden components are divided by the local tenth-percentile income. Columns prefixed `p90_` give mean burden under the named tariff and `above10_` gives the number of homes reaching the 10% threshold. The scenario encodes conversion fraction and seasonal performance. National reach uses all core homes. The map compares each authority’s most exposed quarter with the same authority’s quarter at the 2027 unit rates before conversion.

The source checksums from CREATE job 39013233 are in `data/electrification/manifest.json`. The authorised upstream run requires the existing restated property panels and regional multi-register tariffs. From the FPaR root, set `FUEL_RISK_ROOT` to the project path and submit `england/code/run_electrify.sh` with Slurm. `england/code/export_electrification.py` projects its output to the public data schema. The standard reproduction command recalculates the national percentages, manuscript conversion values, the Figure 6 map shifts and interquartile ranges, and all rows in Supplementary Table 15.

## Upstream calculations

The property-level English analysis ran on King's College London's CREATE HPC. The public entry point starts at the neighbourhood aggregates. The rating-price sensitivity uses the original, fixed rating-method burdens in `data/sensitivity/rating-price-burdens.parquet`. The income-pairing bounds and uprating use separate neighbourhood totals from the restated run. Detailed housing counts remain in the authorised environment. The public profile tables supply group means and whole-MSOA bootstrap intervals.

- In `code/`, `restate.py` reconstructs service costs and standing charges at regional 2021 tariffs. `build_panels.py` writes the restated panels for each authority and certificate window. `risk.py`, `extension.py`, `price_grid.py`, `profiles.py` and `official_rule.py` run on the authorised source inputs. `export_figure_profiles.py` exports the aggregate housing-profile statistics. `restated_analysis.py` and `restated_values.py` compare the original rating-price and restated runs using the full neighbourhood diagnostics. [Shared modelling modules](../code/upstream/scripts/) · [UK source preparation](../docs/upstream_pipeline.md)
- In `code/france/`, `fetch_dpe_national.py` retrieves the certificate pages, `france_build.py` deduplicates dwellings and locates them in IRIS areas, and `france_analysis.py` constructs neighbourhood burdens and département rankings. `france_prices.py` builds the price inputs.
- In `code/us/`, `fetch_lead.sh` retrieves the state tract files, `us_state_prices.py` prepares price moves, and `us_national.py` builds the tract inputs and analyses county rankings under three income definitions.

Source-specific licensing and attribution apply to the provider data. [Rights and attribution](../RIGHTS.md)
