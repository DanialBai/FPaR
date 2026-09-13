# Six-Area Required-Cost and Scenario-Repricing Design

Date: 2026-07-30

Status: needs review; modelling choices approved in conversation on
2026-07-30, written specification awaiting user review

## Purpose

This design governs Work Package 3 (`0.8c`) of the six-area Paper 1 rebuild.
It defines the property-level structural required-cost baseline and the
scenario-repricing engine for Bristol, Manchester, Liverpool, Birmingham,
Solihull, and Westminster.

The central estimand is a **structural required-cost exposure index**. It is
not an observed bill, a reconstruction of metered consumption, or an estimate
of what a particular household actually paid. The index combines:

1. a method-aware inversion of the published EPC Energy Efficiency Rating
   (EER);
2. within-property service weights derived from the EPC heating, hot-water,
   and lighting cost fields;
3. relative changes in the accepted Work Package 2 fuel-price paths; and
4. additive changes in applicable daily standing charges.

Work Package 3 ends with an auditable structural cost-scenario panel. It does
not join income, calculate burden or risk, compare the model with official
fuel poverty, identify hidden exposure, rank cities, or support manuscript
results.

This specification refines and, where the two conflict, supersedes:

- the `Required-Cost and Repricing Contract` in
  `2026-07-18-paper1-six-area-comparative-analysis-design.md`; and
- the required-cost and repricing logic in the legacy Westminster-only
  scripts and outputs.

It does not alter the accepted Work Package 1 property-foundation contract or
the accepted Work Package 2 price-scenario contract.

## Approved Decisions

The following choices are locked for the Work Package 3 implementation plan:

- the main output is a structural required-cost exposure index, not a nominal
  contemporary bill;
- the EPC method version is inferred from `report_type` and effective
  lodgement date, with a separately flagged Full SAP transition period;
- the published integer EER is inverted directly as the central point
  estimate; no `+/- 0.5` rating-rounding interval is produced;
- EPC heating, hot-water, and lighting values are used only as normalised
  service-allocation weights, never as a common-vintage absolute bill;
- hot-water fuel is mapped from its own description where possible rather
  than automatically following the main heating fuel;
- only the scenario change in standing charge is added; an absolute S0
  standing-charge amount is not reconstructed;
- unsupported services and carriers remain in the coverage denominator and
  are never assigned zero risk;
- Direct Debit is central, while Standard Credit and Prepayment are
  normalised price-path sensitivities rather than observed household
  attributes;
- actual-region pricing is primary and the equal-LAD common price is a
  structural counterfactual using an identical eligible denominator;
- the oil S0-oil/S5 branch remains separate from the S1/S2/S3
  gas-and-electricity stress family; and
- Work Package 3 must pass production and independent validation before Work
  Package 4 may calculate risk.

## Paper and Inferential Boundary

The analysis applies historical and contemporary price structures to the
latest-known housing-stock snapshot at 2026-06-30. It is a standardised
counterfactual stress design, not a historical household panel.

The baseline index is expressed in method-specific SAP-reference GBP per year
because the EER formula is defined from a modelled annual energy cost. It must
always be labelled as:

```text
method-specific structural required-cost index (SAP-reference GBP/year)
```

It must not be labelled as:

```text
current annual bill
observed expenditure
metered demand
forecast expenditure
historical household expenditure
```

The official SAP/RdSAP procedures use standard occupancy, standard heating
patterns, regulated energy services, and methodology-specific fuel-price
assumptions. The supplementary EPC cost fields use a different, periodically
updated price basis. Neither quantity is directly comparable with a complete
household bill, which also includes unregulated appliance use and occupant
behaviour.

Method versions also differ in rating equations, price tables, assumptions,
and deflators. Correct version-specific inversion prevents a known formula
error, but it does not turn certificates produced under different methods
into a single observed physical-demand scale. Work Package 3 must therefore
publish method-version composition and method-stratified diagnostics, and
downstream work must retain method version as a sensitivity and adjustment
field.

## Accepted Inputs

The production build is pinned to:

```text
outputs/epc_data_foundation_v1/run_20260717_03/
outputs/six_area_price_spine_v1/run_20260729_05/
```

The build reads:

```text
outputs/epc_data_foundation_v1/run_20260717_03/
  analytical/epc_property_master.parquet
  analytical/sample_membership.parquet

outputs/six_area_price_spine_v1/run_20260729_05/
  analytical/regional_price_spine.parquet
  analytical/six_lad_common_price_spine.parquet
  analytical/property_price_region_bridge.parquet
  analytical/fuel_carrier_crosswalk.csv
  qa/scenario_registry.csv
  qa/source_manifest.csv
  qa/run_manifest.json
```

The implementation must resolve the current canonical pointers, verify that
they identify these accepted analytical contents, and record input paths,
run IDs, Git provenance, row counts, and SHA-256 values in its own manifest.

The income-context layer is not a computational input to Work Package 3.
Its geography and sample identities may be used only for an independent
three-bridge reconciliation check. Income parameters and official
fuel-poverty rates do not enter the required-cost engine.

The following are explicitly prohibited as canonical inputs:

```text
data/all_splits_income_scenarios.xlsx
outputs/baseline_modelling_extract/
outputs/fuel_price_shock_scenarios_v1/
outputs/fuel_price_shock_scenarios_v2/
outputs/risk_metric_layer_v1/
outputs/risk_metric_layer_lambda_free_v2/
outputs/paper1_core_results_v1/
outputs/paper1_core_results_v2/
```

Those are Westminster-only audit assets.

## Readiness Evidence

The accepted input layers reconcile to 1,033,255 unique coverage properties,
six LADs, 1,781 LSOAs, 362 MSOAs, and the four locked sample flags.

The pre-implementation audit found:

| Diagnostic | Preflight value |
|---|---:|
| Coverage properties | 1,033,255 |
| `report_type = 2` | 938,435 |
| `report_type = 3` | 94,820 |
| Inferred RdSAP 2012 | 846,338 |
| Inferred RdSAP 10 | 92,097 |
| Inferred SAP 2012 | 67,977 |
| Inferred SAP 10 | 26,843 |
| Full SAP transition-window flag | 7,271 |
| Retained EER score 100 | 23 |
| Main-carrier price support | 973,847 (94.25%) |

Westminster has materially lower main-carrier support because heat-network
and community-heating properties are outside the regulated
gas/electricity/oil price contract. These values are readiness diagnostics,
not Paper 1 results.

The audit also established that the legacy inverse is not admissible for the
six-area rebuild. It applies the SAP 10 rating equation to every certificate
and uses `D_PARAM = 0.2`, whereas the official method-specific deflators are
0.42 for SAP/RdSAP 2012, 0.36 for SAP 10.2, and 0.42 for RdSAP 10. The legacy
shock engine also converts certificate-vintage supplementary component costs
to implied kWh as though they shared the S0 price basis. Both behaviours are
replaced by this design.

## Method-Version Inference

### Registry

The raw EPC `report_type` and `effective_lodgement_date` fields determine the
central method class:

| `report_type` | Effective lodgement date | Central method class |
|---|---|---|
| `2` | before 2025-06-15 | `rdsap_2012_inferred` |
| `2` | on or after 2025-06-15 | `rdsap_10_inferred` |
| `3` | before 2022-06-15 | `sap_2012_inferred` |
| `3` | on or after 2022-06-15 | `sap_10_inferred` |

The suffix `_inferred` is mandatory. The EPC extract does not expose a
complete observed methodology-version field, so the build must not imply
greater certainty than the data support.

Any `report_type` outside `{2, 3}`, any missing effective lodgement date, or
any unparseable date is a hard schema failure. No transaction-type fallback
is permitted.

### Full SAP transition flag

Full SAP certificates with:

```text
report_type = 3
2022-06-15 <= effective_lodgement_date <= 2023-06-15
```

receive:

```text
sap_version_transition_uncertain = true
```

The central estimate continues to assign SAP 10.2. A predeclared sensitivity
reassigns those certificates to SAP 2012 and reports changes in baseline
cost, scenario cost, ranking, and LAD composition. The transition flag is an
identification warning, not a reason to delete the property from the central
sample.

### Version-composition disclosure

Counts and shares must be published by:

- LAD;
- certificate year;
- `report_type`;
- inferred method class;
- main price carrier; and
- each of the four locked sample flags.

Large LAD differences in inferred method composition are construct-validity
diagnostics and must remain visible in Work Package 4.

## Structural Baseline Inversion

Let:

```text
R_i   = published integer current_energy_efficiency
TFA_i = total_floor_area in m2
ECF_i = method-specific energy cost factor
d_i   = method-specific energy cost deflator
C_i0  = structural required-cost baseline
```

### SAP/RdSAP 2012 equation

For `sap_2012_inferred` and `rdsap_2012_inferred`:

```text
R_break_2012_linear_side = 100 - 13.95 * 3.5 = 51.175

if R_i >= 52:
    ECF_i = (100 - R_i) / 13.95
else:
    ECF_i = 10 ** ((117 - R_i) / 121)

d_i = 0.42
```

### SAP 10.2 equation

For `sap_10_inferred`:

```text
R_break_10_linear_side = 100 - 16.21 * 3.5 = 43.265

if R_i >= 44:
    ECF_i = (100 - R_i) / 16.21
else:
    ECF_i = 10 ** ((108.8 - R_i) / 120.5)

d_i = 0.36
```

### RdSAP 10 equation

For `rdsap_10_inferred`, use the SAP 10 rating equation above with:

```text
d_i = 0.42
```

### Cost inversion

For every method:

```text
C_i0 = ECF_i * (TFA_i + 45) / d_i
```

The official forward equations switch at `ECF = 3.5`. Because the input is a
published integer rating, the inverse branch is unambiguous: 52 or above uses
the SAP 2012 linear inverse, and 44 or above uses the SAP 10 linear inverse.
The implementation must not assume that the rounded constants make the two
continuous-rating expressions algebraically identical at the switch.

The canonical field is:

```text
structural_required_cost_index_s0
```

The output also retains:

```text
published_eer_integer
inferred_method_class
eer_formula_family
eer_branch
eer_break_value
energy_cost_factor
energy_cost_deflator
total_floor_area
structural_cost_basis
```

`structural_cost_basis` is fixed to:

```text
method_specific_sap_reference_gbp_per_year
```

### Published integer rule

The central inverse uses the published integer EER directly. It does not
construct a rating-rounding interval or treat the published integer as an
observed unrounded score.

The method notes must disclose that the original continuous score was rounded
when the EPC was produced. The resulting inverse is a deterministic point
index reconstructed from the published score, not the original software's
unrounded total cost.

### Score 100

The 23 retained records with `R_i = 100` receive:

```text
ECF_i = 0
C_i0 = 0
sap_zero_cost_flag = true
```

They remain in the coverage and central baseline tables. Unit-rate
repricing of a zero structural baseline produces zero unit-rate change;
standing-charge deltas may still produce a positive scenario index. A
predeclared sensitivity excludes these 23 records from aggregations.

No negative baseline is permitted. Scores above 100 were already removed by
the accepted property-foundation rule and may not be reintroduced.

## EPC Component Bridge

### Role of component costs

The following fields provide service structure:

```text
heating_cost_current
hot_water_cost_current
lighting_cost_current
```

They do not provide the central cost level. Their absolute values are not
rebased to S0 prices and are not converted to implied kWh.

This restriction is necessary because supplementary EPC cost information:

- uses prices different from the EER price basis;
- is updated periodically;
- varies by certificate vintage; and
- is not a complete retail bill.

The central method uses only non-negative within-property shares.

### Service values and weights

For service `j` in `{heating, hot_water, lighting}`, let:

```text
A_ij = EPC current component cost for service j
f_ij = mapped canonical service fuel
```

For each canonical fuel `f`:

```text
A_if = sum_j A_ij * I(f_ij = f)
A_i+ = sum_j A_ij
w_if = A_if / A_i+
```

The denominator includes every positive-cost service, including unsupported
services. Supported services are never renormalised upward after an
unsupported service is identified.

For a scenario-eligible property:

```text
w_if >= 0
sum_f w_if = 1
```

If `A_i+ <= 0`, the property can remain baseline eligible but is scenario
ineligible with:

```text
component_weight_total_nonpositive
```

Zero-cost services do not block scenario eligibility solely because their
fuel is ambiguous. Missing, non-finite, or negative component values are hard
record-level eligibility failures even though the accepted foundation should
already prevent them.

### Construct-validity diagnostics

The implementation must reproduce the parent-design bridge diagnostics
between `C_i0` and the raw three-component total:

- Pearson correlation;
- Spearman correlation;
- component-to-baseline ratio distribution;
- share with component total greater than `C_i0`;
- top-decile overlap; and
- top-quintile overlap.

Report each diagnostic by LAD, inferred method class, and certificate year.
Also report the distributions of the heating, hot-water, lighting, gas,
electricity, and oil weights by the same groups.

Ratio diagnostics exclude zero-baseline records from their denominator and
report their count separately. Ranking overlaps use deterministic tie
handling documented in the data dictionary.

These checks diagnose whether the service-weight bridge is stable. They do
not promote the supplementary component total to the central cost measure.

## Service-to-Fuel Mapping

The build must use a versioned, exact-value, reviewed service-fuel crosswalk.
An open-ended regex fallback is not permitted in canonical production.
Previously unseen descriptions stop canonical publication until reviewed.

### Space heating

The heating component maps to the accepted Work Package 2
`canonical_price_carrier` derived from `main_fuel`.

The EPC foundation does not provide a separately costed secondary-heating
component. Where `secondheat_description` indicates secondary heating, retain:

```text
secondary_heating_unallocated = true
```

The heating component still follows the main carrier in the central model.
This is a limitation flag, not a claim that secondary heat has no cost.

### Hot water

The hot-water component is mapped independently:

| Description class | Canonical mapping |
|---|---|
| from main system | main canonical carrier |
| explicit electric immersion, instantaneous electric, or electric assumption | `electricity` |
| explicit mains-gas boiler or multipoint system, with supporting mains-gas evidence | `mains_gas` |
| explicit oil system consistent with the accepted heating-oil carrier | `heating_oil` |
| community or heat-network supply | `heat_network_or_community` |
| from secondary system without a safely identified carrier | `unknown` |
| absent, contradictory, or unreviewed description | `unknown` |

An explicit gas description without sufficient evidence that the fuel is
mains gas is not silently mapped to the regulated mains-gas branch. The
crosswalk may use `mains_gas_flag`, main carrier, and the exact hot-water
description as reviewed inputs.

### Lighting

Fixed lighting maps to:

```text
electricity
```

The accepted Work Package 2 single-rate electricity track is used. The
`energy_tariff` field and off-peak wording are retained as diagnostics only.
No Economy 7, multi-rate, smart, or time-of-use tariff is inferred.

### Other energy services

Cooking and plug-in appliances are outside the regulated EPC cost scope and
are not added.

Ventilation, pumps, fans, cooling, secondary heating, and on-site generation
can affect the inverted EER cost but do not have separate current component
cost fields in the accepted foundation. The normalised three-service bridge
therefore cannot allocate them separately. Preserve:

```text
mechanical_ventilation_unallocated_flag
secondary_heating_unallocated
onsite_generation_unallocated_flag
other_regulated_service_unallocated_flag
```

where the available EPC fields support those diagnostics. Do not invent a
residual fuel split.

## Scenario-Repricing Equation

### Core gas/electricity family

Let:

```text
g = price geography, actual-region or common-reference
q = payment-method track
s = scenario in S0, S1, S2, S3, S4, S6a, S6b, S6c
p_fsgq = scenario unit price for fuel f
p_f0gq = S0 unit price for the same fuel, geography, and payment track
M_i = applicable regulated meter set
SC_ksgq = pence/day standing charge for meter fuel k
```

The unit-rate multiplier is:

```text
r_fsgq = p_fsgq / p_f0gq
```

The unit-rate contribution is:

```text
delta_unit_isgq =
    C_i0 * sum_f w_if * (r_fsgq - 1)
```

The standing-charge contribution is:

```text
delta_standing_isgq =
    365 / 100 * sum_k in M_i (SC_ksgq - SC_k0gq)
```

The pre-floor scenario index is:

```text
C_pre_isgq = C_i0 + delta_unit_isgq + delta_standing_isgq
```

The published scenario index is:

```text
C_isgq = max(0, C_pre_isgq)
```

The output must retain:

```text
delta_unit
delta_standing
delta_total_pre_floor
zero_floor_adjustment
zero_floor_applied_flag
scenario_structural_required_cost_index
scenario_relative_change
```

For `C_i0 > 0`:

```text
scenario_relative_change = (C_isgq - C_i0) / C_i0
```

For the 23 score-100 zero-baseline records, relative change is null by
contract and `sap_zero_cost_flag = true`; it is never represented as zero,
infinity, or an arbitrarily capped percentage.

The decomposition must reconcile:

```text
C_isgq
  = C_i0
  + delta_unit
  + delta_standing
  + zero_floor_adjustment
```

### S0 identity

For every eligible property, geography, and payment track:

```text
C_i,S0,g,q = C_i0
delta_unit_i,S0,g,q = 0
delta_standing_i,S0,g,q = 0
```

S0 is an algebraic identity check, not a separately estimated bill.

### Standing-charge meter assumptions

The central meter set follows the mapped services:

- an electricity meter is included for every scenario-eligible dwelling
  because fixed lighting uses electricity;
- a gas meter is included where the main carrier is mains gas or any
  positive-cost service maps to mains gas;
- an electric-main property with explicitly mapped gas hot water receives
  both electricity and gas standing-charge changes;
- a gas-main property receives electricity and gas standing-charge changes;
- heating oil has no regulated daily standing charge;
- unsupported heat networks and community systems receive no imputed
  regulated standing charge.

Only the scenario difference from S0 is added. The model does not reconstruct
the absolute S0 meter charge already implicit or omitted within the
method-specific EER calculation.

This market-price exposure overlay is deliberately distinct from the SAP
rating treatment of standing charges. It measures sensitivity to a change in
fixed retail charges while preserving the structural S0 anchor.

### Payment-method normalisation

Direct Debit is the central track. For payment method `q`, both unit rates and
standing charges are normalised to that payment method's own S0:

```text
p_fsgq / p_f0gq
SC_ksgq - SC_k0gq
```

Consequently, Direct Debit, Standard Credit, and Prepayment all equal `C_i0`
at S0. The sensitivity tests alternative price paths, not the cross-sectional
payment-method penalty at baseline.

No payment method is assigned to a property and no output may be described as
the observed bill difference between payment groups.

### Actual and common price geographies

Actual-region pricing is primary. Gas/electricity unit rates and standing
charges join through the accepted property-region bridge.

The common-reference track uses only the accepted equal-LAD aggregate price,
constructed from exactly six LAD contributions weighted `1/6`. It is not an
average over unique regions.

Actual and common tracks must contain exactly the same eligible property IDs
for every comparable scenario and payment method. A price join that changes
the denominator is a hard failure.

### Heating-oil branch

The oil branch contains:

```text
S0-oil
S5
```

For a heating-oil property:

```text
r_oil,S5 = oil_price_S5 / oil_price_S0-oil
```

Non-oil service multipliers are held at 1 and standing-charge deltas are held
at 0. The S5 result therefore isolates the heating-oil price shock rather
than constructing a March-to-June combined electricity-and-oil bill.

The oil branch:

- applies only to properties whose main canonical carrier is heating oil;
- uses the national oil price and is not duplicated as actual/common
  geography;
- has `payment_method = not_applicable`;
- never enters the S1/S2/S3 stress mixture; and
- does not infer oil litres from supplementary EPC component costs.

If an oil-main property contains an electric lighting or hot-water weight,
that weight remains in the denominator and has multiplier 1 in S5.

## Eligibility and Denominator Contract

Every coverage property remains in the baseline master. Work Package 3 uses
nested statuses rather than one listwise-deletion flag.

### Baseline eligibility

`baseline_eligible = true` requires:

- `sample_coverage = true`;
- unique, non-missing `property_id`;
- `report_type` in `{2, 3}`;
- valid effective lodgement date;
- finite integer EER from 1 through 100;
- finite positive `total_floor_area`;
- recognised inferred method class;
- finite non-negative `ECF_i`; and
- finite non-negative `C_i0`.

Failure creates one or more explicit baseline reason codes.

### Core-scenario eligibility

`core_scenario_eligible = true` requires:

- baseline eligibility;
- main carrier in `{mains_gas, electricity}`;
- positive component-weight total;
- every positive-cost service mapped to a fuel supported in the core
  gas/electricity family;
- complete actual-region and common-reference prices;
- complete S0, S1, S2, S3, S4, S6a, S6b, and S6c unit and standing values;
  and
- no unreviewed service-description mapping.

### Oil-scenario eligibility

`oil_scenario_eligible = true` requires:

- baseline eligibility;
- main carrier `heating_oil`;
- positive component-weight total;
- a safely mapped heating-oil service share;
- complete S0-oil and S5 prices; and
- no positive-cost service with an unresolved mapping.

### Partial exposure

Where some but not all positive-cost services have supported prices:

```text
partial_exposure_only = true
```

A separate diagnostic may calculate the contribution of supported services
while setting unsupported price changes to zero and leaving their weights in
the denominator. It must be labelled:

```text
supported-service-only partial exposure
```

It may be called a lower-bound diagnostic only for scenarios in which every
applied supported price delta is non-negative. It is never part of the main
scenario panel, risk ranking, or hidden-exposure candidate pool.

### Downstream hidden-exposure status

Work Package 3 does not create a boolean `hidden_exposure_eligible` field that
could be mistaken for a substantive result. It publishes:

```text
downstream_hidden_exposure_status = not_evaluated_wp3
```

Work Package 5 may replace that status only after Work Package 4 produces
QA-passed risk metrics and the official fuel-poverty comparison contract is
applied.

### Reason codes

At minimum, support:

```text
invalid_report_type
invalid_effective_lodgement_date
invalid_eer
invalid_floor_area
nonfinite_ecf
negative_structural_baseline
component_missing_or_nonfinite
component_negative
component_weight_total_nonpositive
main_carrier_unsupported_core
main_carrier_not_oil
service_mapping_unknown
service_carrier_unsupported
actual_region_price_missing
common_reference_price_missing
scenario_price_incomplete
oil_price_incomplete
```

Reason codes are additive and pipe-separated in deterministic sorted order.

## Scenario Applicability

The canonical scenario registry remains the Work Package 2 registry:

| Family | IDs | Application |
|---|---|---|
| Core reference and stress | S0, S1, S2, S3 | Core gas/electricity eligible properties |
| Historical tariff-price buffering | S4 | Core gas/electricity eligible properties |
| Heating-oil robustness | S0-oil, S5 | Oil eligible properties only |
| Contemporary sensitivity | S6a, S6b, S6c | Core gas/electricity eligible properties |

S1/S2/S3 remain a non-probabilistic diagnostic mixture downstream. Work
Package 3 writes the three scenario costs separately and does not calculate
FPaR.

S3 remains an unmitigated underlying-cap counterfactual. S3-S4 remains
historical tariff-price buffering, not causal policy evaluation. S6b-S6c is
not a standing-charge-reallocation experiment.

## Output Architecture

Publish versioned outputs under:

```text
outputs/six_area_required_cost_scenarios_v1/run_<YYYYMMDD_NN>/
```

### Analytical property outputs

```text
analytical/
  property_required_cost_baseline.parquet
  property_service_fuel_weights.parquet
  property_core_scenario_costs.parquet
  property_oil_scenario_costs.parquet
  property_partial_supported_service_costs.parquet
```

Property-level tables are Parquet only. Do not publish million-row CSV files.
They retain `property_id` and geography codes but no address, postcode, UPRN,
or coordinates.

`property_required_cost_baseline.parquet` contains every coverage property.
Scenario fact tables contain only records eligible for that explicitly
labelled panel. The partial table is physically separate from the canonical
core and oil panels.

### Aggregate diagnostic outputs

```text
analytical/
  lad_eligibility_summary.csv
  lad_eligibility_summary.parquet
  method_version_summary.csv
  method_version_summary.parquet
  service_mapping_summary.csv
  service_mapping_summary.parquet
  component_bridge_diagnostics.csv
  component_bridge_diagnostics.parquet
  scenario_engine_diagnostics.csv
  scenario_engine_diagnostics.parquet
  sample_sensitivity_summary.csv
  sample_sensitivity_summary.parquet
```

These are QA and handoff summaries, not manuscript result tables.

### QA and provenance

```text
qa/
  qa_summary.csv
  source_manifest.csv
  run_manifest.json
  data_dictionary.csv
  method_version_registry.csv
  scenario_applicability_registry.csv
  service_fuel_crosswalk.csv
  formula_reference_cases.csv
  independent_validation_summary.csv

notes/
  build_notes.md
  validation_notes.md
```

The reviewed service-fuel crosswalk and method registry used by the build
must also exist as tracked, immutable implementation inputs. The run publishes
hash-identical copies.

### Baseline contract fields

At minimum:

```text
property_id
source_lad_code
ladcd
ladnm
lsoa21cd
msoa21cd
sample_coverage
sample_valid10
sample_strict_uprn
sample_valid10_strict_uprn
report_type
effective_lodgement_date
inferred_method_class
sap_version_transition_uncertain
published_eer_integer
total_floor_area
eer_formula_family
eer_branch
energy_cost_factor
energy_cost_deflator
structural_required_cost_index_s0
structural_cost_basis
sap_zero_cost_flag
canonical_price_carrier
baseline_eligible
core_scenario_eligible
oil_scenario_eligible
partial_exposure_only
eligibility_reason_codes
downstream_hidden_exposure_status
```

### Service-weight contract fields

At minimum:

```text
property_id
heating_component_cost
hot_water_component_cost
lighting_component_cost
component_cost_total
heating_service_carrier
hot_water_service_carrier
lighting_service_carrier
weight_mains_gas
weight_electricity
weight_heating_oil
weight_unsupported
service_mapping_status
service_mapping_reason_codes
electricity_meter_exposure_flag
gas_meter_exposure_flag
secondary_heating_unallocated
mechanical_ventilation_unallocated_flag
onsite_generation_unallocated_flag
offpeak_or_multirate_signal_flag
```

### Scenario fact contract fields

At minimum:

```text
property_id
scenario_family
scenario_id
scenario_role
price_geography
ofgem_region
payment_method
electricity_unit_ratio_vs_reference
gas_unit_ratio_vs_reference
oil_unit_ratio_vs_reference
weight_electricity
weight_mains_gas
weight_heating_oil
delta_unit_electricity
delta_unit_gas
delta_unit_oil
delta_unit_total
delta_standing_electricity
delta_standing_gas
delta_standing_total
structural_required_cost_index_s0
scenario_cost_pre_floor
zero_floor_adjustment
zero_floor_applied_flag
scenario_structural_required_cost_index
scenario_absolute_change
scenario_relative_change
analysis_status
```

Non-applicable fields are null, not zero, except a deliberately held-constant
price ratio, which is 1 and documented by the scenario contract.

## Sensitivity Architecture

The production run must make the following predeclared sensitivities
available without changing the central contract:

1. **Full SAP transition sensitivity**: reassign the flagged 2022-06-15 to
   2023-06-15 Full SAP records to SAP 2012.
2. **Score-100 sensitivity**: exclude the 23 zero-baseline records from
   aggregate diagnostics.
3. **Certificate-validity sensitivity**: select `sample_valid10`.
4. **Strict-UPRN sensitivity**: select `sample_strict_uprn`.
5. **Combined validity/UPRN sensitivity**: select
   `sample_valid10_strict_uprn`.
6. **Common-price sensitivity**: compare actual-region with the equal-LAD
   common-reference track on identical IDs.
7. **Payment-path sensitivity**: compare the three within-payment normalised
   price paths without assigning payment methods to properties.
8. **Method-composition diagnostic**: report central outputs separately for
   the four inferred method classes and show their LAD composition.
9. **Service-mapping diagnostic**: compare the central hot-water mapping with
   a clearly labelled main-fuel-only allocation for records eligible under
   both rules. This is a mapping sensitivity, not an alternative headline
   model.

The sample sensitivities do not require duplicate property-level cost
calculation because the four accepted flags coexist on the baseline and
scenario records. Their aggregate summaries must nevertheless be produced
and validated.

## Hard QA Gates

### Input and identity

- every pinned source exists and matches its recorded SHA-256;
- the EPC and price bridges each contain exactly 1,033,255 unique coverage
  property IDs;
- the joins preserve all coverage property IDs and all four sample flags;
- all six LADs, 1,781 LSOAs, and 362 MSOAs remain represented;
- no legacy Westminster path is opened by the canonical build;
- no address, postcode, UPRN, or coordinate appears in public aggregate
  outputs.

### Method version

- every coverage property has `report_type` in `{2, 3}`;
- method counts reconcile exactly to the source audit;
- all 7,271 central Full SAP transition-window records are flagged;
- the official method registry contains the approved equations and
  deflators;
- the inverse branch assignments match the official `ECF = 3.5` switch and
  the approved integer-rating rules;
- independent reference cases test each method, each formula branch, both
  date cut-offs, and the transition sensitivity;
- forward evaluation of the inverse reconstructs the published integer score
  within `1e-10` before presentation rounding;
- all 23 score-100 records have exactly zero central ECF and baseline cost.

### Service weights and mapping

- every distinct raw hot-water description has one reviewed crosswalk
  disposition;
- no canonical output uses a parser fallback;
- all component inputs used in weights are finite and non-negative;
- every scenario-eligible property has positive component total;
- scenario-eligible weights are non-negative and sum to 1 within `1e-12`;
- unsupported weights are never renormalised into supported fuels;
- every positive-cost service on a canonical scenario row has an applicable
  price or an explicitly held-constant ratio defined by the scenario
  contract;
- mixed-fuel and secondary-heating counts are reported by LAD.

### Price joins and scenario completeness

- every core-eligible property has complete S0-S4 and S6a-S6c rows for actual
  and common price geographies and all three payment paths;
- actual and common property denominators are identical for every comparable
  scenario/payment combination;
- payment tracks have identical S0 structural cost;
- every oil-eligible property has exactly one S0-oil and one S5 row;
- S5 contains only oil-main properties and never enters the core scenario
  mixture;
- no unsupported carrier receives a regulated gas, electricity, or oil
  fallback;
- all price units, VAT status, scenario labels, and roles match the accepted
  Work Package 2 registry.

### Algebra and values

- S0 scenario cost equals `C_i0` within `1e-8` GBP for every core row;
- S0 unit and standing deltas equal zero within `1e-10`;
- each fuel-level unit contribution sums to `delta_unit_total` within
  `1e-8` GBP;
- electricity and gas standing contributions sum to
  `delta_standing_total` within `1e-8` GBP;
- baseline plus unit delta, standing delta, and floor adjustment reconciles
  to the published scenario cost within `1e-8` GBP;
- all price ratios and eligible scenario values are finite;
- no published baseline or scenario cost is negative;
- every zero-floor application is counted and explained by LAD, method, and
  scenario;
- no `NaN` or infinity appears in a non-nullable canonical field.

### Coverage and denominator reporting

- baseline, core, oil, partial, and unsupported counts reconcile to the
  coverage sample without double counting;
- every ineligible record has at least one deterministic reason code;
- coverage and eligibility are reported by LAD, LSOA, carrier, inferred
  method, certificate year, and sample flag;
- unsupported and partial records are absent from main scenario aggregates
  and downstream candidate flags;
- actual/common and payment sensitivities never change eligibility silently.

### Construct diagnostics

- Pearson, Spearman, ratio, component-greater-than-baseline, top-decile
  overlap, and top-quintile overlap are finite wherever the group has enough
  observations;
- insufficient groups are labelled, not converted to zero;
- component and fuel-weight distributions are reported by LAD, method, and
  certificate year;
- method-composition and service-mapping sensitivities are complete.

### Publication and independent validation

- the build writes first to a temporary run directory;
- hard failure prevents publication and does not alter the canonical pointer;
- analytical CSV/Parquet pairs agree on exact categorical fields and
  tolerance-bounded numeric fields;
- independent validation reconstructs critical formulas without importing
  the production calculation function;
- the independent validator reports `0 FAIL`;
- every WARN has a documented cause, affected population, and analytical
  consequence;
- any WARN affecting the central formula, denominator, scenario completeness,
  or hidden-exposure handoff blocks acceptance;
- a deterministic rerun produces hash-identical analytical artifacts,
  excluding explicitly non-analytical timestamps and run metadata.

## Failure Handling

- unknown report types or method-registry values stop the build;
- unreviewed service descriptions stop canonical publication;
- missing required actual-region or common-reference prices stop the affected
  scenario family;
- a mismatch in accepted property IDs or sample flags stops the build;
- unsupported carriers remain represented with reason codes and never receive
  a fallback price;
- a negative pre-floor result is retained for audit, floored only through the
  explicit zero-floor fields, and reported in QA;
- failed temporary runs remain separate audit traces and are never labelled
  canonical;
- the build never overwrites the accepted EPC, income, or price layers.

## Hidden-Exposure Handoff

The downstream substantive construct is:

```text
low official fuel-poverty position
combined with
high modelled fuel-price risk
```

Two mechanisms must remain separate:

1. **why risk is high**: required-cost level, fuel/service composition,
   sensitivity to unit-price shocks, exposure to fixed charges, and limited
   income capacity in Work Package 4; and
2. **why that risk is hidden**: the place or group does not rank highly under
   the present-tense official fuel-poverty indicator and therefore may not
   receive policy priority.

Work Package 3 prepares only the exposure side:

- structural S0 cost;
- scenario cost path;
- fuel-specific unit-rate contributions;
- standing-charge contributions;
- service and carrier composition;
- method/version diagnostics;
- complete-support eligibility; and
- LAD/LSOA denominator coverage.

Work Package 4 will add income distributions and calculate burden, FPaR,
threshold crossing, burden uplift at risk, and AGaR. Work Package 5 will then
join QA-passed LSOA risk summaries to official fuel-poverty rates and
calculate continuous rank divergence and predeclared quadrant diagnostics.

No partial or unsupported property may enter a low-risk or hidden-exposure
category merely because its price carrier was unavailable.

## Completion and Handoff Boundary

Work Package 3 is complete only when:

1. this design and its separate test-first implementation plan have been
   reviewed and approved;
2. the versioned build succeeds from the accepted Work Package 1 and 2
   inputs;
3. all hard gates pass;
4. independent validation reports zero failures;
5. all warnings are bounded and accepted;
6. the baseline, service-weight, core-scenario, oil-scenario, eligibility,
   sensitivity, dictionary, and QA products are published;
7. analytical artifacts rerun deterministically;
8. `AGENTS.md`, `TASKS.md`, and the current workflow note identify the
   accepted run; and
9. the user explicitly accepts the Work Package 3 evidence package.

Work Package 3 completion authorises planning and execution of Work Package
4. It does not authorise Paper 1 quantitative claims, Results prose,
Discussion findings, final figures, or hidden-exposure classification.

## Official Method Sources

- BRE, SAP 2012 specification:
  <https://bregroup.com/documents/d/bre-group/sap-2012_9-92>
- BRE, SAP 10.2 specification:
  <https://bregroup.com/documents/d/bre-group/sap-10-2-14-03-2025>
- BRE, RdSAP 10 specification:
  <https://bregroup.com/documents/d/bre-group/rdsap-10-specification-2026-06-07>
- BRE, SAP method archive and validity information:
  <https://bregroup.com/expertise/energy/sap/sap-10>
- GOV.UK, Standard Assessment Procedure:
  <https://www.gov.uk/guidance/standard-assessment-procedure>
- GOV.UK, technical annex on what EPCs measure:
  <https://www.gov.uk/government/consultations/reforms-to-the-energy-performance-of-buildings-regime/technical-annex-for-chapter-2-what-epcs-measure>
- GOV.UK, April-June 2025 EPC statistical release and RdSAP 10 transition:
  <https://www.gov.uk/government/statistics/energy-performance-of-building-certificates-in-england-and-wales-april-to-june-2025/energy-performance-of-buildings-certificates-statistical-release-april-to-june-2025-england-and-wales>
- GOV.UK, approved calculation methodologies and SAP 10.2 transition:
  <https://www.gov.uk/government/publications/methodologies-for-calculating-the-energy-performance-of-new-buildings-in-england-notice-of-approval-17-march-2025/notice-of-approval-of-the-methodologies-of-calculation-of-the-energy-performance-of-buildings-in-england>
- Ofgem, regional unit rates and daily standing charges:
  <https://www.ofgem.gov.uk/information-consumers/energy-advice-households/energy-price-cap-unit-rates-and-standing-charges>
