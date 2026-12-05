# Hidden heating hardship in energy price crises

Yunfei Bai, Aaron Tesfa Tsion, Raúl Rosales, Barbara Shollock and Wei He

This release accompanies the manuscript of 5 December 2026. It prices heating, hot water and lighting for 15,890,923 English homes at April–September 2021 regional tariffs, then applies the 2021–2022 and January–March 2027 price shocks to the same housing and income baseline. Coverage spans 296 authorities and 33,755 neighbourhoods. Local hotspot rankings use 32,398 assessable neighbourhoods. The cross-country analysis ranks neighbourhoods within 294 English authorities, 88 metropolitan French départements and 677 US counties with at least 20 eligible neighbourhoods apiece.

## Reproduce the paper

Run from the repository root with Python 3.13. The public reproduction uses the aggregate files in this repository.

```bash
python -m pip install -r england/requirements.txt
python england/reproduce.py --verify-only
python england/reproduce.py --recompute
```

The first command after installation checks the archived files and calculates the local hotspot rankings, four price cases, dated international comparisons and heat-pump conversion results. It also verifies the 20 retail price values used in the paper. It compares all 55 numerical cells of main Table 1 and the rows of all 20 supplementary tables with the manuscript, including both panels of Supplementary Table 17. The second command also recomputes the English baseline and sensitivity summaries from neighbourhood data, recalculates the retail table and summaries from six Eurostat and EIA source files, and writes six main figures, nine supplementary figures, main Table 1 as CSV and the supplementary tables as LaTeX. To redraw with the archived English baseline summaries, run `python england/reproduce.py`. Arial is the manuscript’s typeface.

Outputs go to `outputs/england/` by default. Pass `--output DIRECTORY` for another destination. To use the supplementary tables in LaTeX, load `booktabs`, `tabularx`, `array`, `graphicx` and `textcomp`, then input `supplementary-tables/table-values.tex` once.

## Figures and tables

| Figures or tables | Analysis | Main inputs in `data/` |
| --- | --- | --- |
| Figure 1 and Table 1 | Burden and local turnover under the four price cases and dated tariffs | England reference tariffs, price surface, neighbourhood burdens and heating-group counts |
| Figures 2 and 3 | Hotspots shared, entering or leaving under the 2027 cap and single-fuel stresses | Neighbourhood burdens, official fuel-poverty rates, authority outlines and transition profiles |
| Figure 4 | Burden thresholds, income and housing across the electric-heating gradient | Primary and extension neighbourhood aggregates and official-rule comparisons |
| Figure 5 | Local turnover across England, France and the United States, with household price changes abroad | Country system records, turnover curves, dated prices, England’s price surface and the retail price table |
| Figure 6 | Heat-pump conversion by housing efficiency, income and order of conversion | National conversion effects, conversion-order tabulations and neighbourhood rankings |
| Supplementary Figures 1–4 | Hotspot ranks, six English case-area maps, the official-rule comparison and turnover from the 2021 baseline | Neighbourhood burdens, boundaries, official-rule rates and turnover curves |
| Supplementary Figures 5–8 | Regional and housing exposure, regional hotspot profiles, cross-country turnover and heat-pump performance | Regional tabulations, housing profiles, country records and conversion aggregates |
| Supplementary Figure 9 | Gas and electricity price changes in EU countries and US states since 2021 | Eurostat and EIA series in `retail/` and the English price cases |
| Supplementary Tables 1–6 | Tariffs, burden, comparison groups and sensitivity of hotspot membership | Primary and extension neighbourhood records, reference tariffs and regional counts |
| Supplementary Tables 7–13 | Income pairing, classification, relative prices, critical multipliers, housing profiles, model contributions and electric heating | Neighbourhoods, income bounds, price sensitivities and model summaries |
| Supplementary Tables 14–15 | Turnover under single-fuel stresses and dated prices in three countries | English authorities, French départements, US counties and their underlying neighbourhoods and tariffs |
| Supplementary Tables 16–18 | Who gains from conversion, the order of uptake and seasonal performance | `electrification/` national totals, group effects and local rank inputs |
| Supplementary Tables 19–20 | English sample coverage and restatement of the baseline energy cost | English neighbourhood records and `sensitivity/national-restatement.csv` |

## Data sources

The household price series for the international comparison come from Eurostat and the US Energy Information Administration. The archive contains the six source files, the 279 jurisdiction, band and period observations calculated from them, and the summary statistics. [Retail price series, definitions and provider links](data/retail/README.md)

- **England.** The upstream calculation combines Energy Performance Certificates through 30 June 2026, small-area incomes, 2024 official fuel-poverty rates, and Ofgem unit rates and standing charges. `data/tariffs/s0_multiregister.csv` contains the regional baseline inputs for off-peak electricity. The DESNZ metered gas comparison is in `data/sensitivity/metered-gas.json`. The shared case-area boundaries and English authority outlines use the ONS December 2021 LSOA BGC V5 geography. Contains OS data © Crown copyright and database right. Contains National Statistics data © Crown copyright and database right. [EPC, ONS and DESNZ source guide](../docs/third_party_data.md) · [Ofgem tariff cap levels](https://www.ofgem.gov.uk/energy-regulation/domestic-and-non-domestic/energy-pricing-rules/energy-price-cap/energy-price-cap-default-tariff-levels) · [ONS boundary service](https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BGC_V5/FeatureServer)
- **France.** Five-use required energy from existing-dwelling DPE certificates is priced at the French tariffs and paired with the 2021 Filosofi first income decile. IRIS statistical areas form the neighbourhoods. The public files contain 13,627 neighbourhoods in the 88 retained départements, system and group summaries, sample counts and the price assumptions. [ADEME certificates](https://data.ademe.fr/datasets/dpe03existant) · [IRIS geography](https://public.opendatasoft.com/explore/dataset/georef-france-iris) · [INSEE income](https://www.insee.fr/fr/statistiques/8229323) · [Regulated electricity tariffs](https://www.data.gouv.fr/datasets/historique-des-tarifs-reglementes-de-vente-delectricite-pour-les-consommateurs-residentiels) · [Regulated gas tariffs](https://www.data.gouv.fr/datasets/historique-des-tarifs-reglementes-de-vente-de-gaz-naturel-pour-les-consommateurs-residentiels) · [CRE gas reference price](https://www.cre.fr/documents/open-data/construction-du-prix-repere-de-vente-de-gaz-de-la-cre.html)
- **United States.** The 2022 DOE LEAD Tool provides tract-level household counts, income and whole-bill electricity and gas spending. The primary comparison uses households below 30% of area median income, with 60,298 retained tracts across 677 counties. The alternative income definitions and state-level EIA price moves are included. [DOE LEAD data](https://data.openei.org/submissions/6219) · [EIA electricity sales and revenue](https://www.eia.gov/electricity/data/eia861m/) · [EIA residential gas prices](https://www.eia.gov/dnav/ng/ng_pri_sum_a_EPG0_PRS_DMcf_m.htm)

## Heat-pump conversion

The CREATE run covers 15,890,923 homes in 296 English authorities. The conversion pool contains 10,574,866 gas-heated houses and bungalows. The model retains the same delivered heat and income, uses boiler efficiency 0.90 and evaluates seasonal performance factors of 2.5, 2.8 and 3.5. The central case samples conversion shares of 0, 10, 25, 50, 75 and 100% within authorities. Gas-heated flats and maisonettes retain their boilers.

National CSVs in `data/electrification/` contain tariff and heating-group totals, conversion effects by income, tenure and dwelling characteristics, counts by order of conversion, and break-even price histograms. The public Parquet files contain the conversion pool in each of 32,398 assessable neighbourhoods, burden inputs for ten random-order scenarios, and corresponding inputs for nine conversion variants. The local list is the most exposed quarter within each authority with at least 20 eligible neighbourhoods. For the conversion-order comparison, turnover uses the 2021 list of the same converted stock as its reference.

The detailed run on King’s College London CREATE supplied the aggregates and file hashes in `data/electrification/manifest.json`. To rerun from authorised property inputs, set `FUEL_RISK_ROOT` to the original project and submit `sbatch england/code/run_electrify_detail.sh` from the FPaR root. The export program verifies the source hashes and writes the public neighbourhood and national files. The public reproduction begins with those files.

## Upstream calculations

The property-level English analysis ran on King's College London's CREATE HPC. The public entry point starts at the neighbourhood aggregates. The rating-price sensitivity uses the original, fixed rating-method burdens in `data/sensitivity/rating-price-burdens.parquet`. The income-pairing bounds and uprating use separate neighbourhood totals from the restated run. Detailed housing counts remain in the authorised environment. The public profile tables supply group means and whole-MSOA bootstrap intervals.

- In `code/`, `restate.py` reconstructs service costs and standing charges at regional 2021 tariffs. `build_panels.py` writes the restated panels for each authority and certificate window. `risk.py`, `extension.py`, `price_grid.py`, `profiles.py` and `official_rule.py` run on the authorised source inputs. `export_figure_profiles.py` exports the aggregate housing-profile statistics. `restated_analysis.py` and `restated_values.py` compare the original rating-price and restated runs using the full neighbourhood diagnostics. [Shared modelling modules](../code/upstream/scripts/) · [UK source preparation](../docs/upstream_pipeline.md)
- In `code/france/`, `fetch_dpe_national.py` retrieves the certificate pages, `france_build.py` deduplicates dwellings and locates them in IRIS areas, and `france_analysis.py` constructs neighbourhood burdens and département rankings. `france_prices.py` builds the price inputs.
- In `code/us/`, `fetch_lead.sh` retrieves the state tract files, `us_state_prices.py` prepares price moves, and `us_national.py` builds the tract inputs and analyses county rankings under three income definitions.

Source-specific licensing and attribution apply to the provider data. [Rights and attribution](../RIGHTS.md)
