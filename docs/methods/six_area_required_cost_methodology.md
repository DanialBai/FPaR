# Six-Area Structural Required-Cost and Scenario-Repricing Methodology

**Status:** accepted Work Package 3 contract

**Accepted:** 2026-08-03

**Canonical run:** `outputs/six_area_required_cost_scenarios_v1/run_20260803_02/`

**Canonical manifest SHA-256:** `2e2c51694956d1123bef4c40a93aa7720f93e726f8901935f27a33fa4562650d`

## 1. Scope and interpretation

Work Package 3 (WP3) reconstructs one structural required-cost baseline for
every property in the accepted six-area EPC coverage sample and reprices that
baseline under the accepted fuel-price scenarios. The output is a
method-specific SAP-reference GBP-per-year-equivalent **structural index**. It
is not an observed bill, a complete nominal required-energy bill, a burden or
risk metric, or evidence of household fuel poverty. WP3 does not read income
parameters or official fuel-poverty values and publishes
`downstream_hidden_exposure_status = not_evaluated_wp3` for every property.

The canonical build consumes only:

- `outputs/epc_data_foundation_v1/run_20260717_03/`; and
- `outputs/six_area_price_spine_v1/run_20260729_05/`.

It does not read the legacy Westminster baseline, shock, risk, or results
outputs. The income-context layer is reserved for WP4, apart from optional
identity reconciliation.

## 2. Method-version inference and structural baseline

The central method class is inferred only from EPC `report_type` and effective
lodgement date:

| EPC type and date | Inferred method | Count |
|---|---|---:|
| RdSAP (`report_type = 2`), before 2025-06-15 | `rdsap_2012_inferred` | 846,338 |
| RdSAP, on/after 2025-06-15 | `rdsap_10_inferred` | 92,097 |
| Full SAP (`report_type = 3`), before 2022-06-15 | `sap_2012_inferred` | 67,977 |
| Full SAP, on/after 2022-06-15 | `sap_10_inferred` | 26,843 |

The `_inferred` suffix is substantive: the accepted EPC extract does not
contain a complete observed methodology-version field. For the 7,271 Full SAP
certificates lodged from 2022-06-15 through 2023-06-15 inclusive, the central
classification remains SAP 10.2 and
`sap_version_transition_uncertain = true`. A predeclared sensitivity reassigns
only these records to SAP 2012.

Let `R_i` be the published integer current energy-efficiency rating, `TFA_i`
total floor area, `ECF_i` the method-specific energy cost factor, `d_i` the
method-specific deflator, and `C_i0` the structural baseline.
The accepted direct inversions are:

```text
SAP/RdSAP 2012:
    if R_i >= 52: ECF_i = (100 - R_i) / 13.95
    otherwise:    ECF_i = 10 ** ((117 - R_i) / 121)

SAP/RdSAP 10:
    if R_i >= 44: ECF_i = (100 - R_i) / 16.21
    otherwise:    ECF_i = 10 ** ((108.8 - R_i) / 120.5)

C_i0 = ECF_i * (TFA_i + 45) / d_i
```

The deflator is 0.42 for inferred SAP 2012, RdSAP 2012, and RdSAP 10, and
0.36 for inferred SAP 10.2. The inversion uses the published integer rating
directly; it does not reconstruct the original unrounded score or impose a
plus/minus 0.5 interval. All 23 retained score-100 properties therefore have
exactly zero `ECF_i` and `C_i0`; they remain in the central data, their
relative scenario changes are null, and an exclusion sensitivity is provided.

## 3. EPC service-to-fuel bridge

EPC current heating, hot-water, and lighting costs determine within-property
service shares only. Their absolute levels neither replace `C_i0` nor become
implied kWh, litres, or an S0 bill. For service `j` mapped to fuel `f`:

```text
A_if = sum_j A_ij * I(service j maps to fuel f)
A_i+ = sum_j A_ij
w_if = A_if / A_i+
```

The denominator retains supported and unsupported positive-cost services;
supported shares are never renormalised upward. Space heating follows the
accepted main-fuel carrier, fixed lighting maps to single-rate electricity,
and hot water uses an exact-value, versioned crosswalk. The published run
contains exactly one reviewed disposition for each of the 68 hot-water
descriptions observed in the pinned EPC foundation; any unseen or unreviewed
value blocks publication.

The bridge does not allocate secondary heating, ventilation/pumps/fans,
cooling, on-site generation, cooking, or plug loads where the accepted EPC
fields do not provide a separately costed service. Their diagnostic flags are
retained; no residual fuel split is invented.

## 4. Repricing equations

### 4.1 Core gas/electricity panel

For scenario `s`, price geography `g` (actual region or equal-LAD common
reference), payment path `q`, fuel `f`, and applicable meter set `M_i`:

```text
r_fsgq = p_fsgq / p_f0gq

delta_unit_isgq = C_i0 * sum_f w_if * (r_fsgq - 1)

delta_standing_isgq =
    365 / 100 * sum_k in M_i (SC_ksgq - SC_k0gq)

C_pre_isgq = C_i0 + delta_unit_isgq + delta_standing_isgq
C_isgq = max(0, C_pre_isgq)
```

The zero-floor adjustment is published explicitly so that baseline plus unit,
standing-charge, and floor adjustments reconciles to the published scenario
index. S0 is an algebraic identity for every geography/payment path, not an
independently estimated bill. The accepted core panel contains S0-S4 and
S6a-S6c: eight scenarios, two price geographies, and three payment paths, or
48 rows per core-eligible property.

### 4.2 Meter and payment assumptions

An electricity meter is included for every scenario-eligible dwelling because
fixed lighting uses electricity. A gas meter is included where the main
carrier is mains gas or any positive-cost service maps to mains gas.
Heating oil has no regulated daily standing charge, and heat-network or other
unsupported services receive no imputed regulated charge. Only each
scenario's change from its matching S0 is added; WP3 does not reconstruct an
absolute S0 standing charge.

Direct Debit is central. Standard Credit and Prepayment are within-path
sensitivities, each normalised to its own S0 unit rates and standing charges.
No observed payment method is assigned to any property, so these paths cannot
be interpreted as observed cross-sectional payment penalties.

Actual-region prices are primary. The common-reference counterfactual uses the
accepted arithmetic mean of exactly six LAD contributions, each weighted
one-sixth, on identical property IDs.

### 4.3 Heating-oil panel

The physically separate oil panel contains S0-oil and S5 only. For an
oil-main property, the oil share is multiplied by
`oil_price_S5 / oil_price_S0-oil`; all non-oil shares are held at one and
standing-charge deltas at zero:

```text
r_oil,s = oil_price_s / oil_price_S0-oil
C_i,s = max(0, C_i0 + C_i0 * w_i,oil * (r_oil,s - 1))
```

The national oil path is not duplicated by price geography, uses
`payment_method = not_applicable`, does not infer litres, and never enters the
S1/S2/S3 core stress mixture.

### 4.4 Partial supported-service diagnostic

For properties with a mixture of supported and unsupported services, the
separate partial table applies price changes only to supported shares while
leaving unsupported weights in the denominator and their ratios at one. It is
labelled `supported_service_only_partial_exposure`:

```text
C_partial_i,s = max(0,
    C_i0
    + C_i0 * sum_f in supported w_if * (r_f,s - 1)
    + supported regulated-meter standing-charge deltas)

r_f,s = 1 for unsupported services
```

It is a valid lower bound only when every applied supported-price and
standing-charge delta is non-negative; 28,198 fact rows correctly have
`lower_bound_valid_flag = false` because signed deltas can be negative. This
diagnostic is physically excluded from canonical burden, risk-ranking, and
hidden-exposure pools.

## 5. Eligibility and denominators

All 1,033,255 coverage properties are baseline eligible. The disjoint
scenario partition is 962,869 core eligible, 723 oil eligible, and 69,663
partial/unsupported only; no property is silently coded as low risk because a
regulated price is unavailable.

| LAD | Coverage | Core eligible | Core share | Oil eligible | Partial/unsupported only |
|---|---:|---:|---:|---:|---:|
| Bristol, City of | 143,273 | 136,311 | 95.14% | 111 | 6,851 |
| Manchester | 197,571 | 187,011 | 94.66% | 37 | 10,523 |
| Liverpool | 179,006 | 169,473 | 94.67% | 12 | 9,521 |
| Birmingham | 350,788 | 337,807 | 96.30% | 70 | 12,911 |
| Solihull | 60,588 | 58,401 | 96.39% | 479 | 1,708 |
| Westminster | 102,029 | 73,866 | 72.40% | 14 | 28,149 |

The canonical core table contains 46,217,712 facts; the oil table contains
1,446. The physically separate partial table contains 492,194 facts for
10,255 unique properties drawn from the partial/unsupported partition. There
are 64 zero-floor core fact rows, all in S1, and no oil zero-floor row.

Core-eligible counts under the predeclared sample flags are 962,869 for
coverage, 739,852 for certificates valid within ten years, 946,807 for strict
UPRN, and 726,388 for the combined validity/strict-UPRN sensitivity.

## 6. Construct diagnostics and sensitivities

Across all baseline properties, the raw three-component EPC total and the
structural baseline have Pearson correlation 0.8049 and Spearman correlation
0.7989. The component-to-baseline ratio has p10 0.9885, median 1.1092, and p90
2.1085; the component total exceeds the baseline for 86.89% of properties.
Top-decile and top-quintile overlaps are 0.5440 and 0.6021. These results
show that the two levels are not interchangeable; component costs therefore
remain service-share inputs rather than the structural baseline.

The predeclared S3 sensitivities on the 962,869 paired core properties show:

- equal-LAD common-reference rather than actual-region pricing: mean
  common-minus-actual change -13.73 index units, Spearman 0.9995, top-decile
  overlap 0.9802;
- Prepayment rather than the Direct Debit price path: +163.09, Spearman
  0.9996, top-decile overlap 0.9950; and
- Standard Credit rather than Direct Debit: +6.41, Spearman approximately
  1.0000, top-decile overlap 0.9998.

For the 7,271 transition-window Full SAP records, the SAP-2012 reassignment
changes the mean structural baseline by -1.45 index units, with Spearman
0.999998 and top-decile overlap 1.000. The hot-water main-carrier-only
sensitivity would make 973,123 properties eligible, compared with 962,869
centrally; the common intersection is the full central set. Method composition
remains a required WP4 stratification diagnostic rather than a nuisance to be
silently pooled away.

## 7. QA and provenance

The atomic production run reports 30 PASS / 3 WARN / 0 FAIL. The retained
warnings disclose method composition, the Full SAP transition window, and
69,663 partial/unsupported properties outside canonical scenario eligibility.
The stored pre-manifest independent reconstruction reports 12 PASS / 0 WARN /
0 FAIL; the independent validator rerun on the final published tree and
canonical pointer reports 13 PASS / 0 WARN / 0 FAIL. Formula reconstruction
errors are at most approximately `7.28e-12`, and the maximum service-weight
identity error is approximately `1.11e-16`.

The focused WP3 suite passes 44 tests and the upstream regression suite passes
118 tests. Public analytical schemas contain no address, postcode, UPRN,
certificate number, official fuel-poverty value, burden, FPaR, or
hidden-exposure result.

The earlier `.tmp_run_20260803_01` is a non-canonical audit trace. It stopped
because the first QA formulation incorrectly required every partial fact to
be a lower bound; the corrected contract recognises negative-delta scenarios,
was regression-tested, and was the only version used for the accepted run.

## 8. Limitations and downstream handoff

The principal WP3 limitations are the use of rounded published EPC scores;
inferred rather than fully observed SAP/RdSAP versions; different
method-specific price bases and deflators; supplementary service shares from
certificate-vintage component fields; unallocated secondary or other energy
services; unsupported heat networks, LPG, solid fuel/biomass, and unknown
carriers; single-rate electricity; and the absence of observed property-level
payment method, consumption, underheating, household income, or adaptive
capacity.

WP4 may now be independently designed and implemented. It may join the
accepted income distributions to the canonical core and oil eligible facts to
calculate burden, FPaR, threshold-crossing risk, and affordability gap-at-risk.
Partial supported-service facts must remain a coverage diagnostic outside the
canonical risk pool, with exclusions and denominators reported by LAD.

WP5 alone may operationalise hidden exposure: low official LSOA fuel-poverty
position combined with high QA-passed fuel-price risk. Official fuel-poverty
rates must remain outside WP4 estimation and may be joined only after WP4 has
published and passed its independent QA. Thus WP3 authorises WP4 design; it
does not itself identify a hidden-exposure city, LSOA, or household.
