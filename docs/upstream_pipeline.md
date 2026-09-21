# Upstream model code and scope

The default public command starts from validated aggregate inputs. The full property model is preserved under `code/upstream/` for inspection and for researchers who obtain the original source inputs.

## Original computation order

| Stage | Retained code | Required input |
|---|---|---|
| EPC foundation | `scripts/build_epc_data_foundation.py`, `scripts/epc_foundation/` | Six LAD domestic-certificate downloads, June 2026 snapshot; official geography lookups. |
| Official context | `scripts/build_six_area_income_context.py`, `scripts/six_area_income_context/` | EPC bridge, MSOA income, deprivation/population and official fuel-poverty tables. |
| MQD income fitting | `scratch/mqd_independent_v1/build_full_coverage_income.py`, `mqd_fit_independent.py` | ONS administrative income quantiles, 2011–2021 exact-fit geography lookup and relevant 2011 household counts. |
| Income calibration | `scripts/build_six_area_income_context_mqd.py`, `income_distribution_mqd.py` | Accepted MQD candidate and MSOA-mean anchors. |
| Regional prices | `scripts/acquire_six_area_price_inputs.py`, `scripts/six_area_price_spine/` | Official Ofgem, DESNZ, ONSPD and NESO inputs. |
| Required cost | `scripts/build_six_area_required_cost_scenarios.py`, `scripts/six_area_required_cost/` | EPC foundation, price spine and retained service/method registries. |
| Income-linked risk | `scripts/build_six_area_income_linked_risk.py`, `scripts/six_area_income_linked_risk/` | Required costs, fitted income components and metric registries. |
| Hidden exposure | `scripts/build_six_area_hidden_fuel_price_exposure.py`, corresponding package | Risk handoff, official comparator, housing summaries and public boundaries. |
| Dynamic / parametric / coverage | Respective `build_six_area_*` scripts and packages | Accepted historical risk and hidden-exposure layers. |
| S6c and fifteen-state revision | `scripts/build_paper1_price_space_revision.py` | Corrected price-spine v2 and original property analysis inputs. |
| City mechanisms | `scripts/generate_paper1_city_mechanisms.py` | Fixed-group LSOA frames and common/actual-price accounting. |
| Membership transition | `scripts/build_paper1_hidden_membership_transition.py` | Public fifteen-state and LSOA profiles. The public command can rerun this aggregate calculation. |
| Income benchmark (Table S41) | `scripts/generate_paper1_income_benchmark.py` | Published LSOA diagnostics, city income profiles and MSOA calibration summaries; the public runner recomputes the table and three Source Data files. |
| Residual-income comparison | `scripts/generate_paper1_residual_income_fuel_poverty_comparison.py` | Fitted incomes and property costs to build LSOA probabilities; public LSOA data suffice for the released association refits. |

Paths in this table are relative to `code/upstream/`. The income fitter is retained under its original development directory name because that is where the accepted production code and its imports lived. Unrelated exploratory outputs are excluded.

To rebuild upstream, work in a separate copy of `code/upstream/`, install `requirements-upstream.txt`, place provider inputs according to the retained configuration files, and inspect each entry point's `--help`. Canonical run builders enforce pinned input hashes and refuse to overwrite sealed runs. Newly downloaded or revised provider data may require a new declared run and explicit configuration changes; they should not be presented as byte-identical to the September 2026 manuscript.

This release does not package address-level EPC inputs, postcode directories or property-level intermediate Parquet files. It therefore does not claim a one-command reconstruction from raw property data.

## Local adaptations

The original model functions and numerical parameters are unchanged. `code/publication_tables.py` exposes the original S37/S38 and value-writing block as a function; its outputs reproduce the published files byte-for-byte. One publication function accepts a separately stored England outline so that the public bundle needs only the study LSOA boundaries. The outline is the exact dissolve-and-simplify result used by the original figure.

`reproduce.py` supplies public input paths, creates disposable input views for original functions that expect run directories, restores the original plotting contexts, and normalizes empty text cells for CSV round-trip comparisons. It does not alter scientific calculations.

The public verification is separate from the original model QA. Historical original QA counts in the source-data ledger describe the sealed author runs, not a property-level rerun performed by this bundle.


## Adopted manuscript table notes

The public runner retains the original numerical table functions. After each table is calculated, `synchronize_table_notes` compares every non-note line with the current manuscript reference and fails if computed content differs. Only then does it apply the adopted table notes, including the Figure 5c cross-reference. The income-source catalogue is an authored reference table and is copied explicitly. The reproduction report distinguishes this copy from verified computed tables.

The Table S41 generator is copied unchanged from the writing project. `code/income_benchmark.py` provides local aggregate inputs, verifies membership/income/threshold/city/sensitivity identities and checks the regenerated outputs against the published reference. It does not fit incomes or change the risk classifications.
