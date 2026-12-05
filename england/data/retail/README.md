# Household retail gas and electricity prices

Figure 5b and Supplementary Figure 9 compare the change in the price of electricity with the change in the price of gas. The source snapshots below are those used for the 5 December 2026 manuscript.

| Source file in `raw/` | Published series |
| --- | --- |
| `nrg_pc_204.csv` | [Eurostat household electricity prices](https://ec.europa.eu/eurostat/databrowser/view/nrg_pc_204/default/table) |
| `nrg_pc_202.csv` | [Eurostat household gas prices](https://ec.europa.eu/eurostat/databrowser/view/nrg_pc_202/default/table) |
| `nrg_d_hhq.csv` | [Eurostat household energy consumption by end use and fuel](https://ec.europa.eu/eurostat/databrowser/view/nrg_d_hhq/default/table) |
| `eia_sales_revenue.xlsx` | [U.S. Energy Information Administration, monthly electricity sales and revenue by state and sector](https://www.eia.gov/electricity/data/eia861m/) |
| `eia_gas_res_price_m.xls` | [U.S. Energy Information Administration, average monthly residential natural gas prices](https://www.eia.gov/dnav/ng/ng_pri_sum_a_epg0_prs_dmcf_m.htm) |
| `eia_gas_res_cons_m.xls` | [U.S. Energy Information Administration, monthly natural gas deliveries to residential customers](https://www.eia.gov/dnav/ng/ng_cons_sum_a_epg0_vrs_mmcf_m.htm) |

## Reading the table

Each row in `retail_relative_price_moves.csv` identifies a provider (`source`), a jurisdiction (`geo`), an electricity consumption band (`elec_band`) and a comparison period (`period` and `period_label`). The 279 rows include additional European reporting countries and the higher consumption band used for sensitivity analysis. The EU comparison in the figures selects EU members (`eu27`) in the typical electricity band.

`elec_multiple` and `gas_multiple` divide each price by its own 2021 baseline. Their quotient, `relative_move`, is below one when gas prices rose more in proportional terms. `price_ratio_base` and `price_ratio` compare the two fuels per kWh at baseline and in the comparison period. `gas_share_heat` and `elec_share_heat` are shares of household space-heating energy in the Eurostat data. `months` counts matched calendar months for the US estimates. Provider-specific columns are blank for the other provider. The summary JSON gives counts, quantiles and extrema calculated before the CSV values were rounded to four decimal places.

The European baseline is the first half of 2021. The comparison periods are the second half of 2022, the first half of 2023 and the first half of 2026. Prices include taxes. The typical electricity band covers annual consumption of 2,500–4,999 kWh and the higher band covers 5,000–14,999 kWh. The gas band covers 20–199 GJ. The computation uses euro prices for Croatia and Bulgaria across their currency changes.

For the United States, the baseline is calendar 2021. The comparison periods are calendar 2022 and September 2025 to August 2026. Electricity prices use sales weights and gas prices use volume weights. Each state or the District of Columbia needs at least nine matching calendar months. The eligible set comprises 51 jurisdictions in 2022 and 46 in the later period.

## Reproduction

From the repository root, `python england/reproduce.py --recompute` rebuilds this table and its summary from the six sources, checks them against the archived values, verifies all 20 manuscript macros and draws both figures. To calculate the retail table and summary alone, run `python england/code/retail_strip_compute.py --output outputs/retail`.
